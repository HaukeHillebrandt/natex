"""Per-family survey figures (phase survey task 7).

Contract under test: executed families get PNG figures under
``out_dir/figures/`` with ``<family>_``-prefixed stems, recorded in
``FamilyResult.figures`` as out_dir-relative posix paths; non-run families
carry a reason starting "no figure:"; a missing matplotlib (probed ONCE per
survey via ``find_spec``) yields the exact extra-install reason for every
executed family while the survey still completes; a raising figure function
is an isolated presentation failure — the family keeps its statistical
verdict and ``no_figure_reason`` records "figure rendering failed: ...".

Stochastic notes: reuses the task-5/6 calibrated DGPs unchanged (synthetic
rdd at q=9/k=25 — verdict pinned only to {credible, null}; kink DGP seed 0
credible with tau ~ 2.19; bunching on the same uniform draw lands
credible-or-null) — no new stochastic gates.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from natex.data.synthetic import make_synthetic
from natex.survey import figures as survey_figures
from natex.survey import survey

_BUDGET = {"q": 9, "k": 25}  # small explicit test budget (plan task 5 convention)


def _synthetic_csv(root):
    """make_synthetic(n=300) binary-treatment CSV (tests/test_survey_runner.py recipe)."""
    ds, _ = make_synthetic(
        n=300, px=3, pz=2, zeta=6.0, kind="binary", rng=np.random.default_rng(0)
    )
    df = ds.df.copy()
    df.insert(df.columns.get_loc("T"), "holiday",
              np.random.default_rng(1).integers(0, 2, len(df)))
    path = root / "synthetic.csv"
    df.to_csv(path, index=False)
    return path


def _kink_df(seed=0, n=800):
    """Piecewise-linear DGP: slope 0.5 below z=2, 2.5 above (task-6 recipe)."""
    rng = np.random.default_rng(seed)
    z = rng.uniform(0.0, 4.0, n)
    y = 1.0 + 0.5 * np.minimum(z, 2.0) + 2.5 * np.maximum(z - 2.0, 0.0)
    return pd.DataFrame({"z": z, "y": y + rng.normal(0.0, 0.3, n)})


def test_executed_families_have_figures(tmp_path):
    pytest.importorskip("matplotlib")
    csv = _synthetic_csv(tmp_path)
    out = tmp_path / "out"
    res = survey(str(csv), rng=np.random.default_rng(0), out_dir=out, budget=_BUDGET)

    rdd = res.families["rdd"]
    assert rdd.status == "inconclusive", rdd.reason  # 9 replicas cannot give a p of 0.05
    assert rdd.figures, rdd.no_figure_reason  # executed => nonempty figures map
    for rel in rdd.figures.values():
        assert rel.startswith("figures/rdd_")  # <family>_ stem prefix
        assert rel.endswith(".png")
        assert (out / rel).exists()
    assert rdd.no_figure_reason is None

    # Every non-run family carries an explicit "no figure:" reason.
    for name, fam in res.families.items():
        if fam.status in {"skipped", "needs_input"}:
            assert fam.figures == {}
            assert fam.no_figure_reason.startswith("no figure:"), name
    # kink was never run (no declared cutoff): reason names the cause
    assert res.families["kink"].no_figure_reason.startswith(
        "no figure: family did not run ("
    )


def test_no_matplotlib_reasons(monkeypatch, tmp_path):
    """find_spec("matplotlib") -> None: the executed family gets the exact
    extra-install reason (probe is once-per-survey) and the survey completes."""
    real = importlib.util.find_spec
    monkeypatch.setattr(
        survey_figures, "find_spec",
        lambda name, *a: None if name == "matplotlib" else real(name, *a),
    )
    out = tmp_path / "out"
    res = survey(_kink_df(), rng=np.random.default_rng(0), out_dir=out,
                 cutoffs={"z": 2.0})
    kink = res.families["kink"]
    assert kink.status in {"credible", "null"}, kink.reason  # verdict untouched
    assert kink.figures == {}
    assert kink.no_figure_reason == survey_figures.NO_MPL_REASON
    assert kink.no_figure_reason == (
        'no figure: matplotlib not installed (pip install "natex-discovery[plot]")'
    )
    assert (out / "survey.json").exists()


def test_kink_and_bunching_figures(tmp_path):
    """A declared-cutoff/threshold run produces kink_fit_plot / bunching_hist files."""
    pytest.importorskip("matplotlib")
    out = tmp_path / "out"
    res = survey(_kink_df(), rng=np.random.default_rng(0), out_dir=out,
                 cutoffs={"z": 2.0}, thresholds={"z": 2.0}, bunching_window=1.0)

    kink = res.families["kink"]
    assert kink.status in {"credible", "null"}, kink.reason
    fit = [p for p in kink.figures.values() if "kink_fit_" in p]
    assert fit, kink.no_figure_reason
    assert (out / fit[0]).exists()

    b = res.families["bunching"]
    assert b.status in {"credible", "null"}, b.reason
    hist = [p for p in b.figures.values() if "bunching_hist_" in p]
    assert hist, b.no_figure_reason
    assert (out / hist[0]).exists()


def test_figure_failure_is_isolated(monkeypatch, tmp_path):
    """A figure function raising ValueError never changes the family verdict:
    figures are presentation only."""
    pytest.importorskip("matplotlib")
    from natex.report import figures as report_figures

    def boom(*args, **kwargs):
        raise ValueError("boom-fig")

    monkeypatch.setattr(report_figures, "kink_fit_plot", boom)
    res = survey(_kink_df(), rng=np.random.default_rng(0),
                 out_dir=tmp_path / "out", cutoffs={"z": 2.0})
    kink = res.families["kink"]
    assert kink.status == "credible", kink.reason  # task-6 pinned seed-0 verdict
    assert kink.figures == {}
    assert kink.no_figure_reason.startswith("figure rendering failed:")
    assert "boom-fig" in kink.no_figure_reason


def test_multi_cutoff_figures_do_not_overwrite(tmp_path):
    """Multiple cutoffs or thresholds on one column produce distinct figure keys and files."""
    pytest.importorskip("matplotlib")
    out = tmp_path / "out"
    res = survey(
        _kink_df(),
        rng=np.random.default_rng(0),
        out_dir=out,
        cutoffs={"z": [1.5, 2.5]},
        thresholds={"z": [1.5, 2.5]},
        bunching_window=1.0,
    )

    kink = res.families["kink"]
    assert kink.status in {"credible", "null"}, kink.reason
    assert "fit_z=1.5" in kink.figures
    assert "fit_z=2.5" in kink.figures
    assert (out / kink.figures["fit_z=1.5"]).exists()
    assert (out / kink.figures["fit_z=2.5"]).exists()
    assert kink.figures["fit_z=1.5"] != kink.figures["fit_z=2.5"]

    b = res.families["bunching"]
    assert b.status in {"credible", "null"}, b.reason
    assert "hist_z=1.5" in b.figures
    assert "hist_z=2.5" in b.figures
    assert (out / b.figures["hist_z=1.5"]).exists()
    assert (out / b.figures["hist_z=2.5"]).exists()
    assert b.figures["hist_z=1.5"] != b.figures["hist_z=2.5"]


@pytest.mark.parametrize("reverse", [False, True])
def test_qualified_cutoff_figures_do_not_overwrite_columns(tmp_path, reverse):
    """Qualified z=1 and the separate z_1 column keep their own PNG/PDF pairs."""
    pytest.importorskip("matplotlib")
    df = _kink_df()
    df["z_1"] = df["z"] / 2.0
    declarations = {"z_1": 1.0, "z": [1.0, 3.0]}
    if reverse:
        declarations = dict(reversed(list(declarations.items())))
    out = tmp_path / "out"
    res = survey(
        df, rng=np.random.default_rng(0), out_dir=out,
        cutoffs=declarations, thresholds=declarations,
    )

    for family, prefix in (("kink", "fit"), ("bunching", "hist")):
        result = res.families[family]
        assert result.no_figure_reason is None, result.no_figure_reason
        assert set(result.figures) == {f"{prefix}_{key}" for key in ("z_1", "z=1", "z=3")}
        assert len(set(result.figures.values())) == 3
        for relative in result.figures.values():
            png = out / relative
            assert png.is_file()
            assert png.with_suffix(".pdf").is_file()


@pytest.mark.parametrize("family", ["kink", "bunching"])
@pytest.mark.parametrize("keys", [("z=1", "z_1", "z_1_2"), ("Z", "z", "z_2")])
def test_colliding_figure_stems_keep_each_payload(monkeypatch, tmp_path, family, keys):
    """Suffix and case collisions preserve each figure's content across rerenders."""
    from natex.report import figures as report_figures

    def save_payload(out_stem, value):
        png, pdf = Path(f"{out_stem}.png"), Path(f"{out_stem}.pdf")
        png.parent.mkdir(parents=True, exist_ok=True)
        for path in (png, pdf):
            path.write_text(str(value), encoding="utf-8")
        return report_figures.FigurePaths(png=png, pdf=pdf)

    def kink_plot(running, outcome, cutoff, bandwidth, out_stem, **kwargs):
        return save_payload(out_stem, cutoff)

    def bunching_plot(values, threshold, *, out_dir, stem, **kwargs):
        return save_payload(out_dir / stem, threshold)

    monkeypatch.setattr(report_figures, "kink_fit_plot", kink_plot)
    monkeypatch.setattr(report_figures, "bunching_hist", bunching_plot)
    items = [
        {
            "key": key, "column": key, "running": [], "outcome_values": [],
            "cutoff": float(i), "bandwidth": 1.0, "estimate": None,
            "values": [], "threshold": float(i), "p_value": None,
        }
        for i, key in enumerate(keys)
    ]
    artifacts = {"cutoffs" if family == "kink" else "thresholds": items}
    prefix = "fit" if family == "kink" else "hist"

    figures, reason = survey_figures.render_family_figures(family, artifacts, tmp_path)
    assert reason is None
    assert set(figures) == {f"{prefix}_{key}" for key in keys}
    assert len({path.casefold() for path in figures.values()}) == len(keys)
    for i, key in enumerate(keys):
        png = tmp_path / figures[f"{prefix}_{key}"]
        assert png.read_text(encoding="utf-8") == str(float(i))
        assert png.with_suffix(".pdf").read_text(encoding="utf-8") == str(float(i))
    repeated, reason = survey_figures.render_family_figures(family, artifacts, tmp_path)
    assert reason is None
    assert repeated == figures


# ---------------------------------------------------------------------------
# charts show the configuration whose verdict stands beside them
# ---------------------------------------------------------------------------


def _coin_first_df(seed=0, n=300):
    """'coin' (a coin flip) is the first binary column, so the run starts from
    it; the real design is admitted = (points >= 55)."""
    rng = np.random.default_rng(seed)
    points = rng.uniform(0.0, 100.0, n)
    admitted = ((points >= 55.0) ^ (rng.random(n) < 0.02)).astype(int)
    return pd.DataFrame({
        "salary": rng.normal(30.0, 3.0, n) + 2.0 * admitted, "points": points,
        "coin": rng.integers(0, 2, n), "admitted": admitted,
    })


def _spy(monkeypatch, name):
    from natex.report import figures as report_figures

    calls, real = [], getattr(report_figures, name)

    def wrapper(*args, **kwargs):
        calls.append((args, kwargs))
        return real(*args, **kwargs)

    monkeypatch.setattr(report_figures, name, wrapper)
    return calls


def test_rdd_charts_are_drawn_from_the_reported_configuration(monkeypatch, tmp_path):
    pytest.importorskip("matplotlib")
    scatter, density = _spy(monkeypatch, "discovery_scatter"), _spy(monkeypatch, "density_hist")
    rdd = survey(_coin_first_df(), rng=np.random.default_rng(0), out_dir=tmp_path / "out",
                 budget=_BUDGET).families["rdd"]
    best = rdd.diagnostics["best_candidate"]
    assert best["treatment"] == "admitted"
    assert rdd.no_figure_reason is None
    (_, llr), kwargs = scatter[0]
    assert kwargs["names"] == best["forcing"]
    # the colour scale of the chart ends at the LLR in the table beside it
    assert np.max(llr) == pytest.approx(rdd.key_numbers["llr"], rel=1e-9)
    assert density[0][1]["p_value"] == rdd.key_numbers["density_p"]


def test_rdd_charts_are_left_out_when_the_redrawn_scan_differs(monkeypatch, tmp_path):
    """No chart rather than a chart of something else; the effects forest is
    built from the reported numbers and stays."""
    pytest.importorskip("matplotlib")
    from natex.survey import runner as runner_mod

    real = runner_mod.render_family_figures

    def other_llr(name, artifacts, out_dir):
        if name == "rdd":
            artifacts["summary"] = {**artifacts["summary"], "llr": 1e6}
        return real(name, artifacts, out_dir)

    monkeypatch.setattr(runner_mod, "render_family_figures", other_llr)
    rdd = survey(_coin_first_df(), rng=np.random.default_rng(0), out_dir=tmp_path / "out",
                 budget={**_BUDGET, "max_configs": 2}).families["rdd"]
    assert set(rdd.figures) == {"effect_forest"}
    assert rdd.no_figure_reason.startswith("no figure:")


def test_did_chart_is_drawn_from_the_reported_configuration(monkeypatch, tmp_path):
    """Panel with a random binary column 'audit' ahead of the policy 'law'
    (region east, from 2014): the gap chart shows the reported subset and T0."""
    pytest.importorskip("matplotlib")
    rng = np.random.default_rng(0)
    rows = []
    for u in range(20):
        east = u < 12
        level = rng.normal(20.0, 3.0)
        for year in range(2006, 2022):
            on = east and year >= 2014
            rows.append((f"c{u:02d}", "east" if east else "west", year,
                         level + 4.0 * on + rng.normal(), int(rng.random() < 0.5), int(on)))
    df = pd.DataFrame(rows, columns=["county", "region", "year", "wage", "audit", "law"])
    pretrend = _spy(monkeypatch, "pretrend_plot")
    out = tmp_path / "out"
    did = survey(df, rng=np.random.default_rng(0), out_dir=out,
                 budget={"q": 9, "restarts": 2}).families["did"]
    assert did.diagnostics["best_candidate"]["treatment"] == "law"
    assert did.no_figure_reason is None
    (times, gaps, t0), kwargs = next(c for c in pretrend if c[1]["stem"] == "did_pretrend")
    assert t0 == did.key_numbers["t0"] == 2014.0
    # the post-T0 gaps average to the reported difference-in-differences effect
    post = np.asarray(times) >= t0
    assert np.average(gaps[post], weights=kwargs["n"][post]) == pytest.approx(
        did.key_numbers["tau_dd"], rel=1e-9
    )
    assert "| t0 | 2014 |" in (out / "report.md").read_text(encoding="utf-8")
