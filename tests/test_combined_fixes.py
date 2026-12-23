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


def _open_dee(monkeypatch):
    real, real_rdd = importlib.util.find_spec, runner_mod._run_rdd
    monkeypatch.setattr(
        importlib.util, "find_spec",
        lambda name, *a: object() if name in ("torch", "gpytorch") else real(name, *a),
    )

    def credible_rdd(*args, **kwargs):
        res = real_rdd(*args, **kwargs)
        res.status = "credible"
        return res

    monkeypatch.setattr(runner_mod, "_run_rdd", credible_rdd)


def test_dee_debiases_the_scan_the_report_shows(monkeypatch, tmp_path):
    """Noise is drawn once: the debiasing step scans the values of the reported
    scan, not values with new noise, and asks about recorded marks."""
    _open_dee(monkeypatch)
    seen = {}

    def spy(ds, query, scan, **kwargs):
        seen.update(ds=ds, query=query, llr=scan.discoveries[0].llr)
        raise ValueError("stopped by the test before fitting")

    monkeypatch.setattr(runner_mod, "dee_debias", spy)
    survey(_marks(), rng=np.random.default_rng(0), out_dir=tmp_path,
           budget={**BUDGET, "max_configs": 2})
    rep = json.loads((tmp_path / "families/rdd/discover_report.json").read_text())
    best = rep["configs"][rep["best_index"]]
    assert best["candidate"]["treatment"] == seen["ds"].spec.treatment == "grant"
    assert seen["ds"].noise_seed == best["summary"]["ties"]["noise_seed"]
    assert seen["llr"] == pytest.approx(best["llr"], rel=1e-9)
    np.testing.assert_array_equal(seen["ds"].Z_recorded[:, 0], _marks()["mark"])
    assert (seen["query"].min(), seen["query"].max()) == (0.0, 29.0)
