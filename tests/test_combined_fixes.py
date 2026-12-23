"""Where two of the December 2026 fixes meet: each is tested in its own file,
these tests cover what only the combination can break."""

import importlib
import json

import numpy as np
import pandas as pd
import pytest

from natex.data.spec import Dataset, DatasetSpec
from natex.discover import best_dataset, discover
from natex.intake.plans import DesignCandidate, SearchPlan
from natex.rdd.lord3 import lord3_scan
from natex.report.bundle import ResultsBundle
from natex.survey import runner as runner_mod
from natex.survey import survey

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
    ((times, gaps, t0), kwargs), = drawn
    assert t0 == did.key_numbers["t0"]
    assert kwargs["ylabel"] == ylabel
    post = np.asarray(times) >= t0
    gap = np.average(gaps[post], weights=kwargs["n"][post])
    dose = did.key_numbers["dose_dd"] or 1.0
    assert gap / dose == pytest.approx(did.key_numbers["tau_dd"], rel=1e-9)
