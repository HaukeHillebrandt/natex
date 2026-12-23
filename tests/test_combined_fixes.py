"""Where two of the December 2026 fixes meet: each is tested in its own file,
these tests cover what only the combination can break."""

import importlib
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from natex.data.spec import Dataset, DatasetSpec
from natex.discover import best_dataset, discover
from natex.intake.plans import DesignCandidate, SearchPlan
from natex.llm import NullBackend
from natex.rdd.lord3 import lord3_scan
from natex.report.bundle import ResultsBundle
from natex.survey import runner as runner_mod
from natex.survey import survey

discover_mod = importlib.import_module("natex.discover")  # the name is also a function

BUDGET = {"k": 30, "q": 19}


def _marks(n=600, seed=0):
    """Exam marks 0 to 29 (20 rows each). 'coin' is random and comes first;
    'grant' starts at mark 15; the effect of grant on wage is 5."""
    rng = np.random.default_rng([2026, seed])
    mark = rng.integers(0, 30, n)
    grant = (rng.random(n) < np.where(mark >= 15, 0.95, 0.05)).astype(int)
    return pd.DataFrame({"wage": 5.0 * grant + 0.05 * mark + rng.normal(size=n), "mark": mark,
                         "coin": rng.integers(0, 2, n), "grant": grant})


def _coin_first_run(df):
    """A run that starts on coin ~ mark and reports grant ~ mark."""
    start = Dataset(df, DatasetSpec(treatment="coin", outcome="wage", forcing=["mark"],
                                    covariates=["mark"]))
    plan = SearchPlan(candidates=[
        DesignCandidate(design="rdd", treatment=t, outcome="wage", forcing=["mark"])
        for t in ("coin", "grant")
    ])
    rep = discover(start, search_plan=plan, rng=np.random.default_rng(0), budget=BUDGET)
    assert rep.best().candidate.treatment == "grant"
    return start, rep


# ------------------------------------ whole numbers x charts and drafts


def test_the_dataset_behind_the_report_carries_the_reported_noise():
    """best_dataset() is what charts, drafts and dee read. Without the noise of
    the reported scan a new scan of it finds another jump, or none."""
    start, rep = _coin_first_run(_marks())
    won = best_dataset(start, rep)
    assert won.spec.treatment == "grant"
    assert won.noise_seed == rep.best().summary["ties"]["noise_seed"]
    top = lord3_scan(won, k=BUDGET["k"], rng=np.random.default_rng(1)).discoveries[0]
    assert top.llr == pytest.approx(rep.best().llr, rel=1e-12)
    np.testing.assert_array_equal(won.Z_recorded[:, 0], _marks()["mark"])


def test_figures_refuse_the_recorded_values_when_the_report_used_noise(tmp_path):
    """The scan of tied values has another score than the reported one, so its
    chart would contradict the report beside it."""
    pytest.importorskip("matplotlib")
    from natex.report.figures import rdd_figures

    start, rep = _coin_first_run(_marks())
    bundle = ResultsBundle.from_discover(rep, tmp_path, dataset=start, seed=0)
    won = best_dataset(start, rep)
    tied = Dataset(won.df_input, won.spec)
    with pytest.raises(ValueError, match="best_dataset"):
        rdd_figures(bundle, tied, lord3_scan(tied, k=60))
    assert set(rdd_figures(bundle, won, lord3_scan(won, k=BUDGET["k"]))) == {
        "discovery_scatter", "density_hist", "effect_forest"
    }


# ------------------------------------ whole numbers x debiasing


def _gp_extra(monkeypatch):
    real = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec",
        lambda name, *a: object() if name in ("torch", "gpytorch") else real(name, *a),
    )


def _open_dee(monkeypatch):
    """dee applicable without the gp extra and the real rdd result marked credible."""
    _gp_extra(monkeypatch)
    real_rdd = runner_mod._run_rdd

    def credible_rdd(*args, **kwargs):
        res = real_rdd(*args, **kwargs)
        res.status = "credible"
        return res

    monkeypatch.setattr(runner_mod, "_run_rdd", credible_rdd)


def _stop_before_fitting(monkeypatch):
    """Record what the debiasing step was given, without the slow fit."""
    seen = {}

    def spy(ds, query, scan, **kwargs):
        seen.update(ds=ds, query=query, llr=scan.discoveries[0].llr)
        raise ValueError("stopped by the test before fitting")

    monkeypatch.setattr(runner_mod, "dee_debias", spy)
    return seen


def test_dee_debiases_the_scan_the_report_shows(monkeypatch, tmp_path):
    """Noise is drawn once: the debiasing step scans the values of the reported
    scan, not values with new noise, and asks about recorded marks."""
    _open_dee(monkeypatch)
    seen = _stop_before_fitting(monkeypatch)
    survey(_marks(), rng=np.random.default_rng(0), out_dir=tmp_path,
           budget={**BUDGET, "max_configs": 2})
    rep = json.loads((tmp_path / "families/rdd/discover_report.json").read_text())
    best = rep["configs"][rep["best_index"]]
    assert best["candidate"]["treatment"] == seen["ds"].spec.treatment == "grant"
    assert seen["ds"].noise_seed == best["summary"]["ties"]["noise_seed"]
    assert seen["llr"] == pytest.approx(best["llr"], rel=1e-9)
    np.testing.assert_array_equal(seen["ds"].Z_recorded[:, 0], _marks()["mark"])
    assert (seen["query"].min(), seen["query"].max()) == (0.0, 29.0)


# ------------------------------------ corrected p x debiasing


def _rule(points_only, seed, n):
    """'admitted' starts at a line in the plane of salary and points, or at a
    value of points alone. salary comes first: natex guesses it is the outcome."""
    rng = np.random.default_rng([11, seed])
    salary, points = rng.normal(size=n), rng.normal(size=n)
    on = points > 0 if points_only else 0.6 * salary + points > 0
    return pd.DataFrame({"salary": salary, "points": points,
                         "admitted": (on ^ (rng.random(n) < 0.05)).astype(int)})


def test_dee_never_stands_in_a_configuration_that_fails_the_corrected_test(monkeypatch, tmp_path):
    """The reported design is a line through salary and points, so salary cannot
    be its outcome. admitted ~ points has the same p in the first pass (1/20, the
    smallest there is), but it was one of three: with fresh replicas its
    corrected p is far above 0.05. It must not be debiased as 'validated'."""
    _gp_extra(monkeypatch)
    seen = _stop_before_fitting(monkeypatch)
    res = survey(_rule(False, seed=6, n=220), rng=np.random.default_rng(0), out_dir=tmp_path,
                 budget=BUDGET)
    rdd, dee = res.families["rdd"], res.families["dee"]
    assert rdd.status == "credible", rdd.reason
    assert rdd.diagnostics["best_candidate"]["forcing"] == ["salary", "points"]
    assert dee.status == "inconclusive", (dee.status, dee.reason, dee.error)
    assert "admitted on points cannot stand in" in dee.reason
    assert dee.diagnostics["p_corrected"] > 0.05
    assert not seen  # nothing was fitted


def test_dee_reports_the_corrected_p_of_its_stand_in(monkeypatch, tmp_path):
    """A clean cutoff in points: the stand-in passes with as many fresh replicas
    as the winner, and the dee section shows its own p."""
    _gp_extra(monkeypatch)
    res = survey(_rule(True, seed=0, n=300), rng=np.random.default_rng(0), out_dir=tmp_path,
                 budget=BUDGET)
    rdd, dee = res.families["rdd"], res.families["dee"]
    assert rdd.status == "credible", rdd.reason
    assert rdd.diagnostics["best_candidate"]["forcing"] == ["salary", "points"]
    assert dee.status in {"credible", "inconclusive"}, (dee.reason, dee.error)
    assert dee.key_numbers["n_experiments"] > 0  # it ran
    assert (dee.diagnostics["forcing"], dee.diagnostics["outcome"]) == (["points"], "salary")
    assert dee.diagnostics["q_rerun"] == rdd.key_numbers["q_rerun"] == 3 * 20 - 1
    assert dee.diagnostics["p_corrected"] == pytest.approx(3 * dee.diagnostics["p_rerun"])
    assert dee.diagnostics["p_corrected"] <= 0.05


def test_a_coarse_survey_checks_the_stand_in_with_the_coarse_search_too(monkeypatch, tmp_path):
    """--coarse is for large files. The stand-in was calibrated with full scans:
    499 of them take half an hour at 20,000 rows."""
    _gp_extra(monkeypatch)
    _stop_before_fitting(monkeypatch)
    seen = []
    for module in (discover_mod, runner_mod):
        real = getattr(module, "randomization_test", None)
        if real is not None:
            monkeypatch.setattr(module, "randomization_test", lambda *a, _real=real, **k: (
                seen.append((k["Q"], k.get("search") is not None)) or _real(*a, **k)))
    survey(_rule(True, seed=0, n=300), rng=np.random.default_rng(0), out_dir=tmp_path,
           budget={**BUDGET, "coarse": True, "n_coarse": 100})
    assert [q for q, _ in seen] == [19, 19, 19, 59, 59]  # 3 configurations, winner, stand-in
    assert all(coarse for _, coarse in seen)


# ------------------------------------ did: default panel x charts


def _law_panel():
    """20 counties, 2006 to 2021: 'audit' is random and comes first; 'law' starts
    in 2014 in the 6 eastern counties, true effect +4; 'era' has one value per year."""
    rng = np.random.default_rng(0)
    rows = []
    for u in range(20):
        level = rng.normal(20.0, 3.0)
        for year in range(2006, 2022):
            on = u < 6 and year >= 2014
            rows.append((f"c{u:02d}", "east" if u < 6 else "west",
                         "new" if year >= 2014 else "old", year,
                         level + 4.0 * on + rng.normal(), int(rng.random() < 0.5), int(on)))
    return pd.DataFrame(rows, columns=["county", "region", "era", "year", "wage", "audit", "law"])


@pytest.mark.parametrize("budget, region, ylabel", [
    ({}, "east", None),
    # the old trend still returns the side that never adopted: the axis says so
    ({"did_degree": 1}, "west", "subset − other units gap (raw y)"),
])
def test_did_chart_uses_the_panel_of_the_reported_scan(
    monkeypatch, tmp_path, budget, region, ylabel
):
    """The scan leaves 'era' out and starts from another treatment: the chart
    must show the reported group and date, and name the side as the text does."""
    pytest.importorskip("matplotlib")
    figures = importlib.import_module("natex.report.figures")
    drawn, real = [], figures.pretrend_plot
    monkeypatch.setattr(figures, "pretrend_plot",
                        lambda *a, **k: drawn.append((a, k)) or real(*a, **k))
    did = survey(_law_panel(), rng=np.random.default_rng(0), out_dir=tmp_path, time="year",
                 unit="county", budget={"q": 9, "restarts": 2, **budget}).families["did"]
    assert did.diagnostics["best_candidate"]["treatment"] == "law"
    assert did.diagnostics["left_out_columns"] == ["era"]
    assert did.diagnostics["subset_values"] == {"region": [region]}
    # the synthetic control draws the same kind of chart, without group sizes
    ((times, gaps, t0), kwargs), = [chart for chart in drawn if "n" in chart[1]]
    assert t0 == did.key_numbers["t0"]
    assert kwargs["ylabel"] == ylabel
    post = np.asarray(times) >= t0
    gap = np.average(gaps[post], weights=kwargs["n"][post])
    dose = did.key_numbers["dose_dd"] or 1.0
    assert gap / dose == pytest.approx(did.key_numbers["tau_dd"], rel=1e-9)


# ------------------------------------ bunching: declared window x whole numbers


def _bunching(tmp_path, values, window, threshold):
    res = survey(pd.DataFrame({"size": values, "x": np.arange(len(values)) % 7}),
                 rng=np.random.default_rng(0), out_dir=tmp_path, budget=BUDGET,
                 thresholds={"size": threshold}, bunching_window=window)
    return res.families["bunching"]


@pytest.mark.parametrize("window", [5.0, 8.0, 10.0])
def test_bunching_does_not_judge_whole_numbers(tmp_path, window):
    """Employees, ages, marks: 20 equal bins cannot share a few whole numbers
    evenly, and the fit read that as a jump in a smooth density."""
    size = np.random.default_rng(0).lognormal(3.2, 0.6, 8000)
    exact = _bunching(tmp_path / "exact", size, window, 30.0)
    assert exact.status == "null", exact.reason
    whole = _bunching(tmp_path / "whole", np.floor(size), window, 30.0)
    assert whole.status == "inconclusive", whole.reason
    assert "size=30" in whole.reason and "different values" in whole.reason
    assert whole.key_numbers["p_value"] is None


def test_bunching_still_judges_whole_dollars(tmp_path):
    """A step far finer than the bins does no harm: a pile-up is still found."""
    rng = np.random.default_rng(1)
    income = rng.lognormal(10.5, 0.6, 20_000)
    just_above = (income >= 50_000) & (income < 52_000)
    piled = np.where(just_above & (rng.random(income.size) < 0.5), 49_999.0, income)
    assert _bunching(tmp_path / "smooth", np.round(income), 5000.0, 50_000.0).status == "null"
    assert _bunching(tmp_path / "piled", np.round(piled), 5000.0, 50_000.0).status == "credible"


def test_one_whole_number_threshold_does_not_block_the_others(tmp_path):
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"employees": np.floor(rng.lognormal(3.2, 0.6, 5000)),
                       "payroll": rng.lognormal(10.5, 0.6, 5000)})
    b = survey(df, rng=np.random.default_rng(0), out_dir=tmp_path, budget=BUDGET,
               thresholds={"employees": 30.0, "payroll": 50_000.0},
               bunching_window={"employees": 10.0, "payroll": 5000.0}).families["bunching"]
    assert b.status == "null", b.reason
    assert "not every threshold was tested" in b.reason and "employees=30" in b.reason
    assert "degenerate" not in b.reason


# ------------------------------------ order of the verdicts


_TIES = {"ties": {"inconclusive": "400 of 600 neighborhoods could not be cut"}}
_NO_DENSITY = {"density_p": float("nan")}
_NO_ANTICIPATION = {"anticipation_passed": False, "anticipation_note": "nothing moves before T0"}
_OPEN = {"p_corrected": None, "unresolved": "limit reached"}


@pytest.mark.parametrize("family, corrected, changes, status, said", [
    # a scan that could not look says nothing, whatever its p
    ("rdd", 1.0, _TIES, "inconclusive", "could not be cut"),
    ("did", 1.0, {"scan_note": "no group could be compared"}, "inconclusive", "no group could"),
    # then the corrected p: too large is null, also when a check failed or could not run
    ("rdd", 0.24, _NO_DENSITY, "null", "corrected scan p=0.24"),
    ("rdd", 0.24, {"placebo_passed": False}, "null", "corrected scan p=0.24"),
    ("did", 0.24, _NO_ANTICIPATION, "null", "corrected scan p=0.24"),
    ("did", 0.24, {"subset_role": "did not adopt"}, "null", "corrected scan p=0.24"),
    ("rdd", None, _NO_DENSITY, "inconclusive", "limit reached"),
    ("did", None, _NO_ANTICIPATION, "inconclusive", "limit reached"),
    # small enough: the checks decide
    ("rdd", 0.02, _NO_DENSITY, "inconclusive", "density diagnostic unavailable"),
    ("rdd", 0.02, {"placebo_passed": False}, "null", "placebo battery failed"),
    ("did", 0.02, _NO_ANTICIPATION, "inconclusive", "nothing moves before T0"),
    ("did", 0.02, {"composition_passed": False, **_NO_ANTICIPATION}, "null", "composition check"),
    ("rdd", 0.02, {}, "credible", "corrected scan p=0.02"),
    ("did", 0.02, {}, "credible", "corrected scan p=0.02"),
])
def test_which_verdict_wins(monkeypatch, tmp_path, family, corrected, changes, status, said):
    summary = {"placebo_passed": True, "density_p": 0.5, "subset_role": "treated",
               "composition_passed": True, "anticipation_passed": True, "effects": {}, **changes}
    best = SimpleNamespace(summary=summary, p_value=0.01, llr=5.0,
                           candidate=SimpleNamespace(model_dump=lambda: {}, treatment="t"))
    block = {"p_corrected": corrected, "p_rerun": None, "unresolved": None}
    rep = SimpleNamespace(searched={"n_scanned": 12}, best=lambda: best, configs=[],
                          multiplicity=block if corrected else {**block, **_OPEN})
    monkeypatch.setattr(runner_mod, "discover", lambda *a, **k: rep)
    monkeypatch.setattr(runner_mod, f"_{family}_dataset", lambda *a: None)
    monkeypatch.setattr(runner_mod, "_outcome_candidates", lambda *a: [])
    monkeypatch.setattr(runner_mod, "_mechanical_step_column", lambda *a: None)
    intake = SimpleNamespace(search_plan=None, profile=None,
                             prep_plan=SimpleNamespace(column_roles={}))
    res = getattr(runner_mod, f"_run_{family}")(
        None, intake, None, None, None, np.random.default_rng(0), tmp_path, {})
    assert (res.status, said in res.reason) == (status, True), res.reason


# ------------------------------------ a declared instrument is not the treatment


def _iv_only(monkeypatch, df, instruments, tmp_path):
    monkeypatch.setattr(runner_mod, "missing_matplotlib_reason", lambda: "no figures")
    monkeypatch.setattr(runner_mod, "_run_rdd", lambda *a, **k: runner_mod.FamilyResult(
        family="rdd", status="skipped", reason="not needed here"))
    return survey(df, rng=np.random.default_rng(0), out_dir=tmp_path, budget=BUDGET,
                  instruments=instruments).families["iv"]


@pytest.mark.parametrize("instruments", [["won_lottery"], ["won_lottery", "near_school"]])
def test_a_declared_instrument_is_never_the_treatment(monkeypatch, tmp_path, instruments):
    """The lottery is the first yes/no column of the file. The survey took it as
    the treatment: with one instrument none was left, with two it said "null"."""
    rng = np.random.default_rng(3)
    ability, won, near = rng.normal(size=800), rng.integers(0, 2, 800), rng.integers(0, 2, 800)
    wish = 1.6 * won + 1.4 * near + 0.7 * ability + rng.normal(size=800)
    enrolled = (wish > 1.5).astype(int)
    income = 2.0 * enrolled + 0.8 * ability + rng.normal(size=800)
    df = pd.DataFrame({"won_lottery": won, "near_school": near, "enrolled": enrolled,
                       "income": income})
    iv = _iv_only(monkeypatch, df if len(instruments) == 2 else df.drop(columns="near_school"),
                  instruments, tmp_path)
    assert iv.diagnostics["treatment"] == "enrolled", iv.reason
    assert iv.status == "credible", iv.reason
    assert "effect of enrolled on income" in iv.reason
    assert iv.key_numbers["tau"] == pytest.approx(2.0, abs=0.5)


def test_iv_asks_for_the_treatment_if_every_yes_no_column_is_an_instrument(monkeypatch, tmp_path):
    """Hours of training are the treatment, not a yes/no column. The survey took
    one group dummy as the treatment and called an effect of the wrong sign credible."""
    rng = np.random.default_rng(4)
    group = rng.integers(0, 3, 900)
    hours = 0.8 * (group == 1) + 1.2 * (group == 2) + rng.normal(size=900)
    df = pd.DataFrame({"g1": (group == 1) * 1, "g2": (group == 2) * 1, "hours": hours,
                       "wage": hours + rng.normal(size=900)})
    iv = _iv_only(monkeypatch, df, ["g1", "g2"], tmp_path)
    assert iv.status == "needs_input", iv.reason
    assert "g1, g2" in iv.reason and "natex instruments" in iv.reason


@pytest.mark.parametrize("columns", [
    ["won", "hours", "passed", "wage"],  # treatment = hours; passing the exam is a result of it
    ["won", "hours", "female", "wage"],
    ["won", "near", "female", "enrolled", "wage"],
])
def test_iv_asks_if_the_file_does_not_say_which_column_is_the_treatment(
    monkeypatch, tmp_path, columns,
):
    """The next yes/no column after the lottery was taken as the treatment, whatever it was:
    "credible" for an effect of passing the exam on the hours of training before it."""
    rng = np.random.default_rng(5)
    won, near, ability = rng.integers(0, 2, 900), rng.integers(0, 2, 900), rng.normal(size=900)
    hours = 20 + 8 * won + 6 * near + 4 * ability + rng.normal(0, 4, 900)
    df = pd.DataFrame({
        "won": won, "near": near, "hours": hours, "enrolled": (hours > 27) * 1,
        "passed": (0.15 * hours + 0.5 * ability + rng.normal(size=900) > 4) * 1,
        "female": rng.integers(0, 2, 900), "wage": 0.2 * hours + ability + rng.normal(size=900),
    })[columns]
    iv = _iv_only(monkeypatch, df, [c for c in ("won", "near") if c in columns], tmp_path)
    assert iv.status == "needs_input", iv.reason
    assert "natex instruments --treatment" in iv.reason


def _one_policy(first):
    """20 states, 18 years; s04 has the policy from 2010 on (effect 6), others another law."""
    rng = np.random.default_rng(6)
    unit, year = np.repeat(np.arange(20), 18), np.tile(np.arange(18), 20)
    policy = ((unit == 4) & (year >= 10)).astype(int)
    df = pd.DataFrame({
        "state": [f"s{u:02d}" for u in unit], "year": 2000 + year, "post": (year >= 10) * 1,
        "treated": (unit == 4) * 1, "urban": (unit % 3 == 0) * 1, "policy": policy,
        "other_law": ((unit % 7 == 1) & (year >= 13)) * 1,
        "y": rng.normal(size=360) + unit % 5 + 6.0 * policy,
    })
    return df[["state", "year", *first, "y"]]


@pytest.mark.parametrize("half", [{"treated_unit": "s04"}, {"t0": 2010.0}])
@pytest.mark.parametrize(("first", "used"), [
    (None, None),  # "post" gives the date of the unit, "treated" the unit of the date
    (["urban", "policy"], "policy"), (["other_law", "policy"], "policy"),
])
def test_synthetic_control_completes_what_the_analyst_left_open(tmp_path, first, used, half):
    """The analyst names the unit or the date. The column for the other half has to fit;
    without such a column it is the first one, although that cannot be the policy (every
    unit has it, or one unit from the first date on)."""
    if first is None:
        used = "post" if "treated_unit" in half else "treated"
        first = [used, "other_law"]
    df = _one_policy(first)
    sc = runner_mod._run_sc(
        df, runner_mod.study(df, rng=np.random.default_rng(0)),
        runner_mod.DeclaredInputs(unit="state", time="year", **half), None, None,
        np.random.default_rng(0), tmp_path, {},
    )
    assert (sc.diagnostics["treated_unit"], sc.diagnostics["t0"]) == ("s04", 2010.0)
    assert sc.status == "credible", sc.reason
    assert f"effect of {used} on y" in sc.reason


@pytest.mark.parametrize("other", ["urban", "election", "crisis"])
def test_synthetic_control_uses_the_column_that_starts_in_some_units(
    monkeypatch, tmp_path, other,
):
    """Another yes/no column stands before the policy. No unit adopts it later than
    the others, so it cannot be the policy: the family failed ("no donor units")."""
    monkeypatch.setattr(runner_mod, "missing_matplotlib_reason", lambda: "no figures")
    for family in ("rdd", "did"):
        monkeypatch.setattr(runner_mod, f"_run_{family}", lambda *a, _f=family, **k: (
            runner_mod.FamilyResult(family=_f, status="skipped", reason="not needed here")))
    rng = np.random.default_rng(6)
    unit, year = np.repeat(np.arange(20), 18), np.tile(np.arange(18), 20)
    first = {"urban": unit % 2, "election": (year % 4 == 0) * 1,
             "crisis": rng.binomial(1, 0.3, 360)}[other]
    policy = ((unit == 4) & (year >= 10)).astype(int)
    df = pd.DataFrame({"state": [f"s{u:02d}" for u in unit], "year": 2000 + year, other: first,
                       "policy": policy, "y": rng.normal(size=360) + unit % 5 + 6.0 * policy})
    sc = survey(df, rng=np.random.default_rng(0), out_dir=tmp_path, budget=BUDGET,
                unit="state", time="year").families["sc"]
    assert sc.diagnostics["treatment"] == "policy", sc.reason
    assert (sc.diagnostics["treated_unit"], sc.diagnostics["t0"]) == ("s04", 2010.0)
    assert sc.status == "credible", sc.reason


# ------------------------------------ a smooth hump is not a cutoff


@pytest.mark.parametrize("forcing, alone, warned", [
    (["age", "size"], {"age": 0.2, "size": 0.4}, True),
    (["age", "size"], {"age": 0.2, "income": 0.01}, True),  # not one of its columns
    (["age", "size"], {}, True),
    (["age", "size"], {"age": 0.03, "size": 0.4}, False),
    (["age"], {"age": 0.01}, False),
])
def test_a_joint_scan_without_support_from_one_column_carries_a_warning(
    monkeypatch, tmp_path, forcing, alone, warned,
):
    def record(columns, p, treatment="t"):
        c = DesignCandidate(design="rdd", treatment=treatment, forcing=columns)
        return SimpleNamespace(summary={"placebo_passed": True, "density_p": 0.5, "effects": {}},
                               p_value=p, llr=5.0, status="scanned", candidate=c)

    best = record(forcing, 0.01)
    others = [record([c], p) for c, p in alone.items()] + [record(["age"], 0.01, "other")]
    rep = SimpleNamespace(searched={"n_scanned": 1}, best=lambda: best, configs=[best, *others])
    monkeypatch.setattr(runner_mod, "discover", lambda *a, **k: rep)
    monkeypatch.setattr(runner_mod, "_rdd_dataset", lambda *a: None)
    monkeypatch.setattr(runner_mod, "_outcome_candidates", lambda *a: [])
    monkeypatch.setattr(runner_mod, "_mechanical_step_column", lambda *a: None)
    intake = SimpleNamespace(search_plan=None, profile=None,
                             prep_plan=SimpleNamespace(column_roles={}))
    res = runner_mod._run_rdd(
        None, intake, None, None, None, np.random.default_rng(0), tmp_path, {})
    assert res.status == "credible"
    assert ("joint scan over age, size" in res.reason and "smooth hump" in res.reason) == warned
    # without a scan over age or over size there is nothing to say about its p
    assert ("no scan over one of them alone" in res.reason) == (warned and bool(alone))


def test_a_smooth_hump_in_age_is_never_credible_without_a_warning(monkeypatch, tmp_path):
    """Who works rises and falls with age, without any cutoff. The 40 people
    nearest in age and height span many years, and the hump looks like a step."""
    monkeypatch.setattr(runner_mod, "missing_matplotlib_reason", lambda: "no figures")
    rng = np.random.default_rng([2026, 12, 23, 2])
    age, height = rng.uniform(18, 66, 250), rng.normal(170, 9, 250)
    works = rng.random(250) < 0.85 * np.exp(-(((age - 42) / 11) ** 2))
    df = pd.DataFrame({"works": works.astype(int), "age": age, "height": height})
    rdd = survey(df, rng=np.random.default_rng(0), out_dir=tmp_path,
                 budget={"q": 19, "k": 40}).families["rdd"]
    assert rdd.key_numbers["p_corrected"] <= 0.05  # the scan sees "something"
    assert rdd.status != "credible" or "smooth hump" in rdd.reason


# ------------------------------------ whole numbers x calendar time


@pytest.mark.parametrize("extra", [False, True])
def test_rdd_never_scans_calendar_time(monkeypatch, tmp_path, extra):
    """The noise in repeated values made the years of a policy panel scannable:
    the start date of the policy came out as a "credible" running-variable cutoff."""
    monkeypatch.setattr(runner_mod, "missing_matplotlib_reason", lambda: "no figures")
    rng = np.random.default_rng([2026, 12])
    unit, year = np.repeat(np.arange(30), 22), np.tile(np.arange(2000, 2022), 30)
    policy = ((unit % 2 == 0) & (year >= 2010)).astype(int)
    df = pd.DataFrame({"unit": [f"u{u:02d}" for u in unit], "year": year, "policy": policy})
    if extra:
        df["sales"] = rng.normal(size=len(df)) + 2.0 * policy
    res = survey(df, rng=np.random.default_rng(0), out_dir=tmp_path, budget=BUDGET,
                 unit="unit", time="year")
    rdd = res.families["rdd"]
    path = tmp_path / "families" / "rdd" / "discover_report.json"
    scanned = [c["candidate"]["forcing"] for c in json.loads(path.read_text())["configs"]]
    assert scanned == ([["sales"]] if extra else [])
    assert rdd.status == ("null" if extra else "inconclusive"), rdd.reason
    if not extra:
        assert "year" in rdd.reason and "calendar time" in rdd.reason


@pytest.mark.parametrize("extra, declared", [([], None), (["height"], None), ([], "birth_year")])
def test_a_null_names_the_columns_that_were_not_scanned(monkeypatch, tmp_path, extra, declared):
    """A school reform by birth year. The survey leaves the year out and scans the
    guessed outcome (and any other number) instead: its "null" must not read as a
    verdict on the reform. A time column that the user declared needs no remark."""
    monkeypatch.setattr(runner_mod, "missing_matplotlib_reason", lambda: "no figures")
    rng = np.random.default_rng([2026, 12, 31])
    born = rng.integers(1935, 1985, 200)
    stayed = (rng.random(200) < np.where(born >= 1958, 0.9, 0.2)).astype(int)
    df = pd.DataFrame({"stayed_in_school": stayed, "birth_year": born,
                       "earnings": rng.normal(20, 4, 200), "height": rng.normal(175, 8, 200)})
    df = df[["stayed_in_school", "birth_year", "earnings", *extra]]
    rdd = survey(df, rng=np.random.default_rng(0), out_dir=tmp_path, budget=BUDGET,
                 time=declared).families["rdd"]
    assert rdd.status == "null", rdd.reason
    assert ("not scanned, as calendar time: birth_year" in rdd.reason) == (declared is None)
    assert ("natex discover --forcing" in rdd.reason) == (declared is None)


def test_rdd_never_scans_event_time(monkeypatch, tmp_path):
    """Each state starts the policy in its own year, so the policy switches at
    time_to_treat = 0 by construction. --time is taken by the year."""
    monkeypatch.setattr(runner_mod, "missing_matplotlib_reason", lambda: "no figures")
    rng = np.random.default_rng([2026, 12, 24])
    state, year = np.repeat(np.arange(14), 24), np.tile(np.arange(1985, 2009), 14)
    since = year - rng.integers(1991, 2004, 14)[state]
    df = pd.DataFrame({"state": [f"s{s:02d}" for s in state], "year": year,
                       "time_to_treat": since, "policy": (since >= 0).astype(int),
                       "deaths": rng.normal(50, 5, 14)[state] + rng.normal(size=len(state))})
    rdd = survey(df, rng=np.random.default_rng(0), out_dir=tmp_path, budget={"k": 40, "q": 19},
                 unit="state", time="year").families["rdd"]
    assert rdd.status == "inconclusive", rdd.reason
    assert "global deterministic step in the time column 'time_to_treat'" in rdd.reason


@pytest.mark.parametrize("cutoff", [False, True])
def test_a_row_number_is_no_running_variable(monkeypatch, tmp_path, cutoff):
    """Controls first, treated second, participants numbered 1 to n: the number
    'jumps' from untreated to treated at one point, also for a coin flip."""
    monkeypatch.setattr(runner_mod, "missing_matplotlib_reason", lambda: "no figures")
    rng = np.random.default_rng([2026, 12, 9])
    age = rng.uniform(20, 70, 300).round(2)
    treated = rng.random(300) < (np.where(age >= 45, 0.95, 0.05) if cutoff else 0.5)
    df = pd.DataFrame({"arm": treated.astype(int), "age": age, "y": rng.normal(size=300)})
    df = df.sort_values("arm", kind="stable").reset_index(drop=True)
    df.insert(0, "participant", np.arange(1, 301))
    rdd = survey(df, rng=np.random.default_rng(0), out_dir=tmp_path,
                 budget={"k": 50, "q": 19}).families["rdd"]
    assert (rdd.status == "credible") == cutoff, rdd.reason
    searched = rdd.diagnostics["searched"]
    assert "participant" not in searched["role_space"]["forcing"]
    reasons = {e["column"]: e["reason"] for e in searched["excluded"]}
    assert "counts the rows" in reasons["participant"]
    assert "arm depends on the order of the rows" in rdd.reason


@pytest.mark.parametrize("outcome, refuse", [
    ("income", 0), ("income", 3), ("income", 12), ("employed", 0),
])
def test_a_file_with_one_row_per_value_is_no_negative_result(
    monkeypatch, tmp_path, outcome, refuse,
):
    """One row per income percentile, the poorest 40 are eligible. The percentile goes up
    by 1 per row, like a row number, so it is left out. The survey said "null: scan p=0.35":
    tested, nothing there. Without another numeric column it asked for a running variable."""
    monkeypatch.setattr(runner_mod, "missing_matplotlib_reason", lambda: "no figures")
    rng = np.random.default_rng([2026, 12, 4])
    percentile = np.arange(1, 101)
    eligible = (percentile <= 40).astype(int)
    eligible[rng.choice(40, refuse, replace=False)] = 0
    y = rng.normal(size=100) + eligible
    df = pd.DataFrame({"percentile": percentile, "eligible": eligible,
                       outcome: y if outcome == "income" else (y > 0.5).astype(int)})
    rdd = survey(df, rng=np.random.default_rng(0), out_dir=tmp_path,
                 budget={"k": 30, "q": 19}).families["rdd"]
    assert rdd.status == "inconclusive", rdd.reason
    if outcome == "employed":  # no other numeric column, so nothing was scanned
        assert "percentile" in rdd.reason and "natex discover --forcing" in rdd.reason
        return
    # the cause first: the terminal cuts the reason
    assert rdd.reason.startswith("percentile was left out"), rdd.reason
    assert "natex discover --treatment eligible --forcing percentile" in rdd.reason


def test_a_switch_in_file_order_may_have_a_few_exceptions():
    on = np.repeat([0.0, 1.0], [70, 30])
    few, many = on.copy(), on.copy()
    few[[3, 80, 85]], many[::3] = 1 - few[[3, 80, 85]], 1 - many[::3]
    coin = np.random.default_rng(0).integers(0, 2, 100).astype(float)
    best_5 = (np.arange(100) < 5) * 1.0  # correlation 0.38
    fuzzy = np.random.default_rng(1).random(200) < np.repeat([0.85, 0.08], [80, 120])
    found = [runner_mod._follows_row_order(np.asarray(t, dtype=float)) for t in (
        on, 1 - on, few, np.r_[np.nan, on], on * 2, best_5, fuzzy,
        many, coin, np.zeros(9), np.ones(9), np.full(9, np.nan))]
    assert found == [True] * 7 + [False] * 5


def test_a_row_number_beside_a_coin_flip_keeps_the_negative_result(monkeypatch, tmp_path):
    """The usual file: numbered, not sorted by arm. No cutoff in age is a real "null"."""
    monkeypatch.setattr(runner_mod, "missing_matplotlib_reason", lambda: "no figures")
    rng = np.random.default_rng([2026, 12, 6])
    df = pd.DataFrame({"id": np.arange(1, 151), "arm": rng.integers(0, 2, 150),
                       "age": rng.uniform(20, 70, 150).round(2)})
    rdd = survey(df, rng=np.random.default_rng(0), out_dir=tmp_path,
                 budget={"k": 30, "q": 19}).families["rdd"]
    assert rdd.status == "null", rdd.reason
    assert "id was not tested" in rdd.reason


@pytest.mark.parametrize("name", ["rank in class", "Unnamed: 0"])
def test_the_command_for_a_left_out_rank_can_be_pasted(monkeypatch, tmp_path, name):
    """Without quotes the shell splits a name with spaces. "Unnamed: 0" is the index that
    pandas saved with a file sorted by arm: no rank, so "null" for age stays."""
    monkeypatch.setattr(runner_mod, "missing_matplotlib_reason", lambda: "no figures")
    rng = np.random.default_rng([2026, 12, 8])
    df = pd.DataFrame({name: np.arange(120), "arm": np.repeat([0, 1], 60),
                       "age": rng.uniform(20, 70, 120).round(2)})
    rdd = survey(df, rng=np.random.default_rng(0), out_dir=tmp_path,
                 budget={"k": 30, "q": 19}).families["rdd"]
    if name == "Unnamed: 0":
        assert rdd.status == "null" and name not in rdd.reason, rdd.reason
    else:
        assert rdd.status == "inconclusive", rdd.reason
        assert "--treatment arm --forcing 'rank in class'" in rdd.reason


def test_firms_in_file_order_keep_the_negative_result(monkeypatch, tmp_path):
    """Persons sorted by firm, and whole firms are trained: by chance training follows the
    file order a little (correlation 0.44). No cutoff in age is a real "null"."""
    monkeypatch.setattr(runner_mod, "missing_matplotlib_reason", lambda: "no figures")
    rng = np.random.default_rng([2026, 12, 27])
    trained = np.isin(np.repeat(np.arange(20), 10), [0, 1, 2, 4, 5, 8, 11, 13, 16])
    df = pd.DataFrame({"id": np.arange(200), "trained": trained.astype(int),
                       "age": rng.uniform(20, 65, 200).round(1)})
    rdd = survey(df, rng=np.random.default_rng(0), out_dir=tmp_path,
                 budget={"k": 40, "q": 19}).families["rdd"]
    assert rdd.status == "null", rdd.reason
    assert "id was not tested" in rdd.reason


@pytest.mark.parametrize("encodings", [{"grant": "ordinal"}, {}])
def test_a_left_out_rank_beside_a_treatment_in_words(monkeypatch, tmp_path, encodings):
    """The analyst's plan turns no/yes into 0/1. The note reads the prepared column, not
    the words of the file. Without that step the words cannot be scanned, and the note
    must not stop the run."""
    monkeypatch.setattr(runner_mod, "missing_matplotlib_reason", lambda: "no figures")

    class Analyst(NullBackend):
        def complete(self, request):
            answer = super().complete(request)
            if request.task == "prepare":
                answer.content = {"encodings": encodings}
            elif request.task == "search_plan":
                answer.content = {"candidates": [{
                    "design": "rdd", "treatment": "grant", "outcome": "income",
                    "forcing": ["age"], "rationale": "", "priority": 1.0}]}
            return answer

    rng = np.random.default_rng([2026, 12, 28])
    granted = rng.random(150) < np.repeat([0.9, 0.1], 75)
    df = pd.DataFrame({"rank": np.arange(1, 151), "grant": np.where(granted, "yes", "no"),
                       "female": rng.integers(0, 2, 150), "age": rng.uniform(20, 60, 150),
                       "income": rng.normal(size=150)})
    rdd = survey(df, rng=np.random.default_rng(0), out_dir=tmp_path, guidance=Analyst(),
                 budget={"k": 40, "q": 19}).families["rdd"]
    assert rdd.status == ("inconclusive" if encodings else "null"), rdd.error or rdd.reason
    assert ("--treatment grant --forcing rank" in rdd.reason) == bool(encodings)


def test_a_distance_to_the_cutoff_is_no_row_number(monkeypatch, tmp_path):
    """One row per month of age around 23, where insurance ends (as in the published data on
    emergency visits): the months run from -60 to 60, and a row number never starts below 0."""
    monkeypatch.setattr(runner_mod, "missing_matplotlib_reason", lambda: "no figures")
    from_23 = np.arange(-60, 61)
    df = pd.DataFrame({"from_23": from_23, "uninsured": (from_23 > 0).astype(int),
                       "visits": np.random.default_rng(1).normal(size=121) - (from_23 > 0)})
    rdd = survey(df, rng=np.random.default_rng(0), out_dir=tmp_path,
                 budget={"k": 30, "q": 19}).families["rdd"]
    assert rdd.status == "credible", rdd.reason
    assert rdd.diagnostics["best_candidate"]["forcing"] == ["from_23"]


# ------------------------------------ repeated values x rows that come in groups


def _villages(seed, rule, m=40, n_each=15):
    """Every person of a village has the village's size and its treatment."""
    rng = np.random.default_rng([2026, 12, seed])
    size = rng.normal(1000, 200, m).round(1)
    order = rng.permutation(m)
    treated = {"at random": order % 2 == 0, "two at random": order < 2,
               "from 1000 on": size >= 1000}[rule]
    return pd.DataFrame({"help": np.repeat(treated, n_each).astype(int),
                         "size": np.repeat(size, n_each), "age": rng.normal(40, 9, m * n_each)})


@pytest.mark.parametrize(("rule", "status"),
                         [("at random", "inconclusive"), ("two at random", "inconclusive"),
                          ("from 1000 on", "credible")])
def test_groups_that_share_value_and_treatment(monkeypatch, tmp_path, rule, status):
    """40 villages are 40 cases, not 600: treatment by lottery passed as a cutoff
    once noise in the repeated sizes let the scan cut between the villages. A
    lottery that only two villages win is no different."""
    monkeypatch.setattr(runner_mod, "missing_matplotlib_reason", lambda: "no figures")
    res = survey(_villages(0, rule), rng=np.random.default_rng(0), out_dir=tmp_path,
                 budget={"k": 50, "q": 19})
    rdd = res.families["rdd"]
    assert rdd.key_numbers["p_corrected"] <= 0.05  # the scan alone would be convinced
    assert rdd.status == status, rdd.reason
    assert ("rows with the same size" in rdd.reason) == ("at random" in rule)


def test_a_group_column_does_not_hide_a_cutoff_in_another_column():
    """Marks decide on the scholarship, and schools differ in their marks, so pupils
    of one school are treated alike. The best cut of the joint scan runs along the
    mark: it compares pupils, not schools."""
    rng = np.random.default_rng(8)
    school, size = np.repeat(np.arange(40), 15), rng.permutation(np.arange(100, 900, 20))
    mark = (62 + rng.normal(0, 9, 40)[school] + rng.normal(0, 11, 600)).round(1)
    df = pd.DataFrame({"scholarship": rng.random(600) < np.where(mark >= 70, 0.85, 0.1),
                       "mark": mark, "school_size": size[school]}).astype({"scholarship": int})
    ds = Dataset(df, DatasetSpec(treatment="scholarship", forcing=["mark", "school_size"],
                                 covariates=["mark", "school_size"]))
    ds = ds.break_ties(np.random.default_rng(0))
    assert _shared(ds.T, df["school_size"])  # the schools alone would raise the flag
    res = lord3_scan(ds, k=50)
    influence = dict(zip(ds.spec.forcing, np.abs(res.discoveries[0].normal), strict=True))
    assert influence["mark"] > 0.9
    assert "grouped" not in discover_mod.tie_report(ds, res)


def _shared(t, x, k=50):
    ratio = discover_mod.shared_treatment(np.asarray(t, float), np.asarray(x, float), k)
    return ratio is not None and ratio > discover_mod.MAX_SHARED_TREATMENT


def test_shared_treatment_tells_groups_from_rows():
    rng = np.random.default_rng([2026, 12, 23])
    age = rng.integers(18, 81, 600)
    rows = {  # every row for itself
        "no pattern": rng.random(600) < 0.4,
        "sharp cutoff": age >= 50,
        "fuzzy cutoff": rng.random(600) < np.where(age >= 50, 0.8, 0.2),
        "three cutoffs": np.isin(np.digitize(age, [30, 45, 60]), [1, 3]),
        "smooth hump": rng.random(600) < 0.9 * np.exp(-(((age - 48) / 14) ** 2)),
        "amount with a step": 10 + 0.1 * age + 5.0 * (age >= 65),
        "amount in tiers of 5 years": age // 5,
        "ten cutoffs": (age // 6) % 2 == 0,
        "three treated rows": np.arange(600) < 3,
    }
    assert [name for name, t in rows.items() if _shared(t, age)] == []
    many = np.repeat(np.arange(18.0, 81.0), 300)  # small true differences, many rows per age
    assert not _shared(rng.random(many.size) < np.repeat(rng.normal(0.4, 0.05, 63), 300), many)
    size = np.repeat(rng.normal(1000, 200, 60), 12)  # 60 groups of 12 rows
    half = np.repeat(rng.permutation(60) < 30, 12)
    groups = {
        "lottery between groups": half,
        "policy from the 7th year on": half & (np.tile(np.arange(12), 60) >= 6),
        "amount per group": np.repeat(rng.normal(size=60), 12),
        "lottery that two groups win": np.repeat(np.isin(np.argsort(np.argsort(size[::12])),
                                                         [20, 45]), 12),
    }
    assert [name for name, t in groups.items() if not _shared(t, size)] == []
    assert discover_mod.shared_treatment(half[::12].astype(float), size[::12], 50) is None


# ------------------------------------ policy search without groups


@pytest.mark.parametrize("region", [False, True])
def test_did_needs_a_column_that_groups_the_units(monkeypatch, tmp_path, region):
    """One state of 30 starts a policy, the file has no other column: the search
    sees only the whole panel, before and after. That is no "null". With regions
    of which half adopts, the search may also return the whole panel, but then a
    column that groups the states was there."""
    monkeypatch.setattr(runner_mod, "missing_matplotlib_reason", lambda: "no figures")
    rng = np.random.default_rng([2026, 12, 3])
    unit, year = np.repeat(np.arange(30), 14), np.tile(np.arange(2000, 2014), 30)
    policy = ((unit % 2 == 0 if region else unit == 3) & (year >= 2007)).astype(int)
    df = pd.DataFrame({"state": [f"s{u:02d}" for u in unit], "year": year, "policy": policy,
                       "y": rng.normal(size=unit.size) + 2.0 * policy})
    if region:
        df["region"] = np.where(unit < 14, "north", "south")
    did = survey(df, rng=np.random.default_rng(0), out_dir=tmp_path, budget=BUDGET,
                 unit="state", time="year").families["did"]
    assert did.diagnostics["subset_values"] == {}  # the whole panel
    assert did.status == "inconclusive", did.reason
    assert ("no column describes groups" in did.reason) == (not region), did.reason


def test_a_copy_of_the_unit_column_gives_did_its_groups(monkeypatch, tmp_path):
    """Ten of 30 states start a policy with an effect of 3, and 20 never do. The reason
    said that there is no comparison group; now it names the way to use those 20."""
    monkeypatch.setattr(runner_mod, "missing_matplotlib_reason", lambda: "no figures")
    rng = np.random.default_rng([2026, 12, 26])
    unit, year = np.repeat(np.arange(30), 20), np.tile(np.arange(2000, 2020), 30)
    policy = ((unit < 10) & (year >= 2010)).astype(int)
    df = pd.DataFrame({"state": [f"s{u:02d}" for u in unit], "year": year, "policy": policy,
                       "sales": rng.normal(50, 5, 30)[unit] + 3.0 * policy + rng.normal(size=600)})

    def did(data):
        return survey(data, rng=np.random.default_rng(0), out_dir=tmp_path, budget={"q": 19},
                      unit="state", time="year").families["did"]

    reason = did(df).reason
    assert "a copy of the unit column" in reason and "for a few, see synthetic control" in reason
    found = did(df.assign(state_name=df["state"]))
    assert found.diagnostics["subset_values"] == {"state_name": [f"s{u:02d}" for u in range(10)]}
    assert found.key_numbers["tau_dd"] == pytest.approx(3.0, abs=0.4)


@pytest.mark.parametrize("extra", ["saved_index", "gdp", "area", "coin"])
def test_did_policy_of_one_unit_is_no_negative_result(monkeypatch, tmp_path, extra):
    """The same start of a policy in one state of 30, in a file with one more column. None
    of them singles the state out, and the survey said "null: scan p=0.50" again. A treatment
    that changes back and forth at random is still "null"."""
    monkeypatch.setattr(runner_mod, "missing_matplotlib_reason", lambda: "no figures")
    rng = np.random.default_rng([2026, 12, 5])
    unit, year = np.repeat(np.arange(30), 14), np.tile(np.arange(2000, 2014), 30)
    policy = ((unit == 3) & (year >= 2007)).astype(int)
    if extra == "coin":
        policy = rng.integers(0, 2, unit.size)
    df = pd.DataFrame({"state": [f"s{u:02d}" for u in unit], "year": year, "policy": policy,
                       "y": rng.normal(size=unit.size) + 2.0 * policy})
    if extra == "saved_index":  # pandas: to_csv() without index=False
        df.insert(0, "Unnamed: 0", np.arange(unit.size))
    else:
        df["x"] = rng.normal(size=30)[unit] if extra == "area" else rng.normal(size=unit.size)
    did = survey(df, rng=np.random.default_rng(0), out_dir=tmp_path, budget=BUDGET,
                 unit="state", time="year").families["did"]
    if extra == "coin":
        assert did.status == "null", did.reason
    else:
        assert did.status == "inconclusive", did.reason
        assert did.reason.startswith("1 of 30 units switch policy on one date"), did.reason


def test_did_jobs_found_and_lost_between_two_waves_are_no_policy(monkeypatch, tmp_path):
    """Every change falls between the same two dates, but in both directions: nobody
    started a policy, and "no group stands out" is a real negative result."""
    monkeypatch.setattr(runner_mod, "missing_matplotlib_reason", lambda: "no figures")
    rng = np.random.default_rng([2026, 12, 7])
    df = pd.DataFrame({"person": [f"p{i:03d}" for i in range(120)] * 2,
                       "wave": np.repeat([1, 2], 120), "employed": rng.integers(0, 2, 240),
                       "age": np.tile(rng.integers(20, 60, 120), 2), "y": rng.normal(size=240)})
    did = survey(df, rng=np.random.default_rng(0), out_dir=tmp_path, budget=BUDGET,
                 unit="person", time="wave").families["did"]
    assert did.status == "null", did.reason


# ------------------------------------ one generator


def test_same_seed_same_survey(monkeypatch, tmp_path):
    """Noise for ties and fresh replicas both come from the seed of the run: a
    second run gives the same numbers."""
    monkeypatch.setattr(runner_mod, "missing_matplotlib_reason", lambda: "no figures")
    df = _marks(300).drop(columns="wage")

    def run(out, seed):
        survey(df, rng=np.random.default_rng(seed), out_dir=out, budget=BUDGET, seed=seed)
        return json.loads((out / "survey.json").read_text())["families"]

    first = run(tmp_path / "a", 3)
    assert first["rdd"]["key_numbers"]["q_rerun"] > BUDGET["q"]
    assert first["rdd"]["diagnostics"]["ties"]["n_tied_rows"] == len(df)
    assert first == run(tmp_path / "b", 3)
    other = run(tmp_path / "c", 4)
    seeds = [r["rdd"]["diagnostics"]["ties"]["noise_seed"] for r in (first, other)]
    assert seeds[0] != seeds[1]
