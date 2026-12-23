"""The best of m scanned configurations is judged on m times its p-value.

Each scan p is valid for one configuration. ``best()`` picks the smallest of
all of them, so comparing it with 0.05 called pure noise "credible" in about
half of the surveys. Contract under test: ``discover()`` multiplies the best p
by the number m of scanned configurations. The q replicas of the scan are too
few for that product, so it calibrates the best configuration ALONE again with
m (q + 1) - 1 fresh ones, and records what it could not resolve. The rdd and
did gates, the reports, the paper, the brief and the CLI use the result.
"""

import importlib
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from natex.cli import app
from natex.data.spec import Dataset, DatasetSpec
from natex.discover import ConfigRecord, DiscoverReport, discover
from natex.intake.plans import DesignCandidate, SearchPlan
from natex.report.bundle import ResultsBundle
from natex.report.paper import render_paper
from natex.report.research_brief import research_brief
from natex.survey import runner as runner_mod
from natex.survey import survey

# the package attribute natex.discover is the function, not the module
discover_mod = importlib.import_module("natex.discover")

Q = 19  # first pass: the smallest possible p is exactly 0.05
NOISE_SEED = 5  # one of seeds 0-29 (3, 5, 15) that the old gate called credible


def _noise(seed, n=100):
    """Nothing to find: three numeric columns and one coin flip."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "a": rng.gamma(3, 1, n), "b": rng.uniform(0, 10, n), "c": rng.normal(size=n),
        "promo": rng.integers(0, 2, n),
    })


def _cross_section(jump=False):
    """Two coin-flip treatments over one forcing column; with ``jump``, B is a
    clean step in it."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "x": rng.normal(size=60), "A": rng.integers(0, 2, 60), "B": rng.integers(0, 2, 60),
    })
    if jump:
        df["B"] = (df["x"] > 0).astype(int)
    spec = DatasetSpec(treatment="A", outcome=None, forcing=["x"], covariates=["x"])
    plan = SearchPlan(candidates=[
        DesignCandidate(design="rdd", treatment=t, forcing=["x"]) for t in ("A", "B")
    ])
    return Dataset(df, spec), plan


def _panel():
    """The same for did: two coin-flip treatments on 8 units x 8 periods."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "unit": np.repeat(np.arange(8), 8), "t": np.tile(np.arange(8.0), 8),
        "A": rng.integers(0, 2, 64), "B": rng.integers(0, 2, 64),
    })
    spec = DatasetSpec(treatment="A", outcome=None, forcing=[], covariates=["unit"],
                       unit="unit", time="t")
    plan = SearchPlan(candidates=[
        DesignCandidate(design="did", treatment=t, unit="unit", time="t") for t in ("A", "B")
    ])
    return Dataset(df, spec), plan


def _scan(monkeypatch, design="rdd", first=None, rerun=None, plan=True, **budget):
    """``discover()`` with real scans and stubbed p-values: ``first`` by
    treatment for the first pass, ``rerun`` for any other replica count.
    Returns the report and the (treatment, replicas) calibration calls."""
    first = first or {"A": 0.4, "B": 0.05}
    q = budget.setdefault("q", Q)
    calls = []

    def calibrate(ds, res, *, Q, **kw):
        calls.append((ds.spec.treatment, Q))
        p = first[ds.spec.treatment] if Q == q else rerun
        if isinstance(p, Exception):
            raise p
        return SimpleNamespace(p_value=p, observed_max_llr=res.discoveries[0].llr,
                               null_kind="stub")

    name = "randomization_test" if design == "rdd" else "panel_randomization_test"
    monkeypatch.setattr(discover_mod, name, calibrate)
    ds, search_plan = _cross_section() if design == "rdd" else _panel()
    rep = discover(ds, design=design, search_plan=search_plan if plan else None,
                   rng=np.random.default_rng(1),
                   budget={"k": 20, "restarts": 1, "windows": [2.0], **budget})
    return rep, calls


# ---------------------------------------------------------------------------
# 1. the correction in discover()
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("design", ["rdd", "did"])
def test_only_the_best_configuration_is_rerun_with_enough_replicas(monkeypatch, design):
    rep, calls = _scan(monkeypatch, design, rerun=1 / 40)
    assert calls == [("A", Q), ("B", Q), ("B", 39)]  # 20 * 2 - 1, the best one only
    assert rep.multiplicity == {
        "n_configs": 2, "p_value": 0.05, "q": Q, "p_rerun": 1 / 40, "q_rerun": 39,
        "p_corrected": 0.05, "unresolved": None,
    }
    assert rep.best().p_value == 0.05  # the first pass is reported as it was
    assert json.loads(rep.to_json())["multiplicity"] == rep.multiplicity


@pytest.mark.parametrize("q,limit,n", [(29, 9999, 59), (29, 45, 45), (99, 9999, 199)])
def test_rerun_keeps_the_resolution_of_a_single_p(monkeypatch, q, limit, n):
    """2 (q + 1) - 1 replicas: 2 x p moves in steps of 1 / (q + 1) again, unless
    the limit is lower (39 is the fewest that can reach 0.05)."""
    rep, calls = _scan(monkeypatch, rerun=1 / (n + 1), q=q, q_rerun_max=limit)
    assert calls[-1] == ("B", n)
    assert rep.multiplicity["q_rerun"] == n
    assert rep.multiplicity["p_corrected"] == pytest.approx(2 / (n + 1))


def test_no_rerun_when_the_scan_had_as_many_replicas(monkeypatch):
    rep, calls = _scan(monkeypatch, first={"A": 0.4, "B": 0.01}, q=99, q_rerun_max=99)
    assert len(calls) == 2
    assert rep.multiplicity["p_corrected"] == 0.02
    assert rep.multiplicity["p_rerun"] is None


def test_no_rerun_when_the_best_p_misses_by_itself(monkeypatch):
    rep, calls = _scan(monkeypatch, first={"A": 0.4, "B": 0.1})
    assert len(calls) == 2
    assert rep.multiplicity["p_corrected"] == 0.2


def test_a_single_configuration_needs_no_correction(monkeypatch):
    rep, calls = _scan(monkeypatch, first={"A": 0.05}, plan=False)
    assert calls == [("A", Q)]
    assert rep.multiplicity["n_configs"] == 1
    assert rep.multiplicity["p_corrected"] == 0.05


def test_replica_limit_leaves_the_p_unresolved(monkeypatch):
    rep, calls = _scan(monkeypatch, q_rerun_max=38)
    assert len(calls) == 2  # no rerun that could not settle it
    assert rep.multiplicity["p_corrected"] is None
    for number in ("2 ", "39", "38"):
        assert number in rep.multiplicity["unresolved"]


def test_failed_rerun_is_recorded_never_fatal(monkeypatch):
    rep, _ = _scan(monkeypatch, rerun=ValueError("replica has one class"))
    assert [r.status for r in rep.configs] == ["scanned", "scanned"]
    assert rep.multiplicity["p_corrected"] is None
    assert "replica has one class" in rep.multiplicity["unresolved"]


def test_nothing_scanned_has_no_correction(monkeypatch):
    rep, _ = _scan(monkeypatch, max_configs=0)
    assert rep.best() is None and rep.multiplicity is None


def test_rerun_leaves_the_first_pass_bit_identical():
    """The rerun draws AFTER the whole scan, from the same Generator."""
    ds, plan = _cross_section(jump=True)

    def run(**budget):
        rep = discover(ds, search_plan=plan, rng=np.random.default_rng(3),
                       budget={"k": 20, "q": Q, **budget})
        payload = json.loads(rep.to_json())
        return payload.pop("multiplicity"), payload["configs"], payload["best_index"]

    with_rerun, without = run(), run(q_rerun_max=0)
    assert with_rerun[0]["q_rerun"] == 39 and without[0]["q_rerun"] is None
    assert with_rerun[1:] == without[1:]
    assert with_rerun == run()  # same seed, same numbers


@pytest.mark.parametrize("q", [19, 99])
def test_the_boundary_is_exact_for_every_count(q):
    """m * p must not end up a rounding error above 0.05: 1 of 20 passes and
    2 do not, 5 of 100 pass and 6 do not."""
    times, passing = discover_mod._times, (q + 1) // 20
    for m in range(1, 501):
        n = m * (q + 1)
        assert times(passing / n, m) <= runner_mod.ALPHA < times((passing + 1) / n, m)


def test_a_missing_p_stays_missing():
    assert np.isnan(discover_mod._times(float("nan"), 12))  # not 1.0


def test_level_matches_the_survey_gate():
    assert discover_mod._LEVEL == runner_mod.ALPHA


def _passing(m, q, first=None):
    """The whole rule on 4,000 simulated searches (standard error at most 0.8
    points): the share the old gate passes and the share that passes now. The
    exact p of noise is uniform, and a replica exceeds the observed maximum
    with that probability. ``first``: the exact p of one real design."""
    rng = np.random.default_rng(m + q)
    budget = {"q": q, "q_rerun_max": 9999}
    cand = DesignCandidate(design="rdd", treatment="A", forcing=["x"])
    raw = corrected = 0
    n_sim = 4000
    for _ in range(n_sim):
        exact = rng.uniform(size=m)
        if first is not None:
            exact[0] = first
        p = (1 + rng.binomial(q, exact)) / (q + 1)
        best = int(np.argmin(p))
        records = [ConfigRecord(cand, "plan", "scanned", 1.0, float(v)) for v in p]

        def rerun(n, exact_best=exact[best]):
            return SimpleNamespace(p_value=(1 + rng.binomial(n, exact_best)) / (n + 1))

        block = discover_mod._correct_for_search(records, best, rerun, budget)
        raw += p[best] <= 0.05
        corrected += block["p_corrected"] <= 0.05
    return raw / n_sim, corrected / n_sim


@pytest.mark.parametrize("m,q", [(3, 99), (12, 19), (12, 99), (40, 99)])
def test_search_over_pure_noise_passes_at_most_five_percent(m, q):
    old, new = _passing(m, q)
    assert old > 0.13
    assert new < 0.06


@pytest.mark.parametrize("m", [5, 12])
def test_a_clear_design_among_many_still_passes(m):
    """Exact p 0.001. The fewest replicas that can reach 0.05 (20 m - 1) would
    lose one in five of them among 12, and one in ten among 5."""
    assert _passing(m, 99, first=0.001)[1] > 0.95


# ---------------------------------------------------------------------------
# 2. the survey gates
# ---------------------------------------------------------------------------


def _block(**kw):
    return {"n_configs": 12, "p_value": 0.01, "q": 99, "p_rerun": 1 / 1200, "q_rerun": 1199,
            "p_corrected": 0.01, "unresolved": None, **kw}


def _gate(monkeypatch, tmp_path, family, block, p=0.01, n_scanned=12):
    """The family runner on a report whose other checks all pass."""
    summary = {
        "placebo_passed": True, "placebo_holm": {"c": 0.6}, "density_p": 0.5,
        "composition_passed": True, "anticipation_passed": True, "effects": {},
    }
    best = SimpleNamespace(
        summary=summary, p_value=p, llr=5.0,
        candidate=SimpleNamespace(model_dump=lambda: {}, treatment="A"),
    )
    rep = SimpleNamespace(searched={"n_scanned": n_scanned}, best=lambda: best, configs=[])
    if block is not None:
        rep.multiplicity = block
    monkeypatch.setattr(runner_mod, "discover", lambda *a, **k: rep)
    monkeypatch.setattr(runner_mod, f"_{family}_dataset", lambda *a: None)
    monkeypatch.setattr(runner_mod, "_outcome_candidates", lambda *a: [])
    monkeypatch.setattr(runner_mod, "_mechanical_step_column", lambda *a: None)
    intake = SimpleNamespace(
        search_plan=SimpleNamespace(ranked=lambda: [], budget={}),
        prep_plan=SimpleNamespace(column_roles={}), profile=None,
    )
    return getattr(runner_mod, f"_run_{family}")(
        None, intake, None, None, None, np.random.default_rng(0), tmp_path, {}
    )


@pytest.mark.parametrize("family", ["rdd", "did"])
def test_gate_uses_the_corrected_p(monkeypatch, tmp_path, family):
    fam = _gate(monkeypatch, tmp_path, family, _block())
    assert fam.status == "credible", fam.reason
    for text in ("corrected", "12", "0.00083", "1199"):
        assert text in fam.reason
    key = fam.key_numbers
    assert (key["n_configs_scanned"], key["p_value"], key["p_corrected"]) == (12, 0.01, 0.01)
    assert (key["p_rerun"], key["q_rerun"]) == (1 / 1200, 1199)
    assert any("best of 12" in c and "smallest" in c for c in fam.diagnostics["caveats"])

    fam = _gate(monkeypatch, tmp_path, family, _block(p_rerun=6 / 1200, p_corrected=0.06))
    assert fam.status == "null"
    assert "corrected" in fam.reason and "above 0.05" in fam.reason


@pytest.mark.parametrize("family", ["rdd", "did"])
def test_unresolved_p_is_inconclusive(monkeypatch, tmp_path, family):
    block = _block(p_rerun=None, q_rerun=None, p_corrected=None, unresolved="limit reached")
    fam = _gate(monkeypatch, tmp_path, family, block)
    assert fam.status == "inconclusive"
    assert "limit reached" in fam.reason


@pytest.mark.parametrize("family", ["rdd", "did"])
def test_report_without_a_correction_is_multiplied_in_the_gate(monkeypatch, tmp_path, family):
    assert _gate(monkeypatch, tmp_path, family, None).status == "null"  # 12 x 0.01
    one = _gate(monkeypatch, tmp_path, family, None, n_scanned=1)
    assert one.status == "credible"
    assert one.reason.startswith("scan p=0.010 at or below 0.05")  # wording as before


@pytest.mark.parametrize("family", ["rdd", "did"])
def test_raw_p_above_the_level_keeps_its_reason(monkeypatch, tmp_path, family):
    block = _block(p_value=0.12, p_rerun=None, q_rerun=None, p_corrected=1.0)
    fam = _gate(monkeypatch, tmp_path, family, block, p=0.12)
    assert (fam.status, fam.reason) == ("null", "scan p=0.12 above 0.05")


def _survey_rdd(df, tmp_path, seed=0):
    return survey(df, rng=np.random.default_rng(seed), out_dir=tmp_path,
                  budget={"q": Q, "k": 25}).families["rdd"]


def test_pure_noise_that_was_credible_is_not(tmp_path):
    fam = _survey_rdd(_noise(NOISE_SEED), tmp_path)
    summary = json.loads(
        (tmp_path / "families" / "rdd" / "discover_report.json").read_text()
    )
    best = summary["configs"][summary["best_index"]]
    # every condition of the old gate holds: it said "credible"
    assert best["p_value"] <= 0.05
    assert best["summary"]["placebo_passed"] is not False
    assert best["summary"]["density_p"] > 0.05
    assert fam.status == "null"
    assert "corrected" in fam.reason
    text = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert fam.reason in text and "| p_corrected |" in text


def test_strong_jump_is_still_credible(tmp_path):
    rng = np.random.default_rng(5)
    df = _noise(5, n=200)
    df["promo"] = (rng.uniform(size=200) < np.where(df["b"] > 6, 0.95, 0.05)).astype(int)
    fam = _survey_rdd(df, tmp_path)
    assert fam.status == "credible", fam.reason
    assert fam.key_numbers["p_corrected"] <= 0.05
    assert "b" in fam.diagnostics["best_candidate"]["forcing"]


def test_too_few_replicas_are_no_negative_result(tmp_path):
    """With 9 replicas the smallest possible p is 0.1: a cutoff that everybody
    can see was "null", which means "tested, nothing there"."""
    df = _noise(5, n=200)
    df["promo"] = (df["b"] > 6).astype(int)
    fam = survey(df, rng=np.random.default_rng(0), out_dir=tmp_path,
                 budget={"q": 9, "k": 30}).families["rdd"]
    assert fam.key_numbers["p_value"] == pytest.approx(0.1)
    assert fam.status == "inconclusive"
    assert "9 null replicas" in fam.reason and "--q" in fam.reason


# ---------------------------------------------------------------------------
# 3. what a reader sees: paper, brief, command line, old bundles
# ---------------------------------------------------------------------------


def _bundle(tmp_path, block, n_scanned=12, p=0.01):
    records = [
        ConfigRecord(
            DesignCandidate(design="rdd", treatment="A", outcome="y", forcing=[f"x{i}"]),
            "exhaustive", "scanned", 5.0, p if i == 0 else 0.5, 1,
            {"center_z": [0.0], "placebo_passed": True, "placebo_holm": {"c": 0.6},
             "density_p": 0.5, "effects": {}},
        )
        for i in range(n_scanned)
    ]
    searched = {"n_total": n_scanned, "n_scanned": n_scanned}
    report = DiscoverReport(records, searched, 0, None, multiplicity=block)
    return ResultsBundle.from_discover(report, tmp_path), report


def _texts(bundle, tmp_path, monkeypatch):
    pytest.importorskip("jinja2")
    monkeypatch.setattr("natex.report.paper.shutil.which", lambda _cmd: None)
    return {
        "md": render_paper(bundle, "md", tmp_path).markdown.read_text(encoding="utf-8"),
        "tex": render_paper(bundle, "latex", tmp_path).tex.read_text(encoding="utf-8"),
        "brief": research_brief(bundle, tmp_path).read_text(encoding="utf-8"),
    }


def test_paper_and_brief_show_count_raw_and_corrected_p(tmp_path, monkeypatch):
    bundle, _ = _bundle(tmp_path, _block())
    bundle.save()
    assert ResultsBundle.load(tmp_path).results["multiplicity"] == _block()
    for name, text in _texts(bundle, tmp_path, monkeypatch).items():
        assert "Corrected p-value = 0.01. This is the best of 12 scanned config" in text, name
        assert "0.000833" in text and "1199" in text, name
    for ext in ("md", "tex"):  # no sentence passes the raw p off as calibrated for the search
        text = (tmp_path / f"paper.{ext}").read_text(encoding="utf-8")
        assert "every p-value reported here" not in text
        assert "not for the best of several" in text


def test_unresolved_and_single_configuration_texts(tmp_path, monkeypatch):
    block = _block(p_rerun=None, q_rerun=None, p_corrected=None, unresolved="limit reached")
    for name, text in _texts(_bundle(tmp_path, block)[0], tmp_path, monkeypatch).items():
        assert "Corrected p-value not resolved" in text and "limit reached" in text, name
    one = _block(n_configs=1, p_rerun=None, q_rerun=None, p_corrected=0.01)
    for name, text in _texts(_bundle(tmp_path, one, 1)[0], tmp_path, monkeypatch).items():
        assert "Corrected p-value" not in text, name  # nothing to correct


def test_bundle_saved_before_the_correction_gets_the_plain_product(tmp_path, monkeypatch):
    bundle, report = _bundle(tmp_path / "a", None)
    old = [bundle]
    del bundle.results["multiplicity"]
    payload = json.loads(report.to_json())
    del payload["multiplicity"]
    (tmp_path / "discover_report.json").write_text(json.dumps(payload), encoding="utf-8")
    old.append(ResultsBundle.load(tmp_path))
    for b in old:
        for name, text in _texts(b, tmp_path, monkeypatch).items():
            assert "Corrected p-value = 0.12. This is the best of 12 scanned" in text, name


def test_discover_command_prints_the_corrected_p(tmp_path, monkeypatch):
    csv = tmp_path / "noise.csv"
    _noise(1).to_csv(csv, index=False)
    runner = CliRunner()
    assert runner.invoke(app, ["study", str(csv), "--out", str(tmp_path)]).exit_code == 0
    monkeypatch.setattr(discover_mod, "_correct_for_search", lambda *a: _block())
    res = runner.invoke(app, [
        "discover", "--plan", str(tmp_path / "intake_report.json"), str(csv),
        "--k", "25", "--q", "1", "--out", str(tmp_path / "d"),
    ])
    assert res.exit_code == 0, res.output
    assert "Corrected p-value = 0.01. This is the best of 12 scanned configurations" in res.output
