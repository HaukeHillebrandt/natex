"""Running variables in whole numbers: age in years, exam marks, points.

Rows with the same running value cannot be cut apart. With many rows per value
the scan therefore missed the cutoff, the effect step crashed and took the scan
with it, valid designs looked manipulated, and the order of the rows changed the
result. ``Dataset.break_ties`` spreads repeated values inside their own gap
with seeded noise; every step reads the same noisy values, and people read the
recorded ones.
"""

import importlib
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

import natex.cli as cli_mod
from natex.data.spec import Dataset, DatasetSpec
from natex.discover import discover
from natex.estimate.local2sls import local_2sls, wald_estimate
from natex.rdd.lord3 import Discovery, lord3_scan
from natex.report.paper import _effects_rows
from natex.survey import runner as runner_mod
from natex.survey import survey
from natex.validate.density import density_test

discover_mod = importlib.import_module("natex.discover")  # natex.discover is the function
CUT = 15  # the treatment chance jumps from 5% to 95% at x = 15
BUDGET = {"k": 30, "q": 19}


def _whole(n=600, seed=0, values=30, cut=CUT):
    """n / values rows per whole number; the effect of t on y is 5.

    The data get their own stream: with the seed of the analysis, the first null
    replica would reuse the draws that made the data."""
    rng = np.random.default_rng([2026, seed])
    x = rng.integers(0, values, n)
    t = (rng.random(n) < np.where(x >= cut, 0.95, 0.05)).astype(int)
    return pd.DataFrame({"x": x, "t": t, "y": 5.0 * t + 0.05 * x + rng.normal(size=n)})


def _ds(df, outcome=None, forcing=("x",), covariates=()):
    return Dataset(df, DatasetSpec(treatment="t", outcome=outcome, forcing=list(forcing),
                                   covariates=[*forcing, *covariates]))


def _run(csv, *extra, command="discover"):
    args = [command, str(csv), "--treatment", "t", "--outcome", "y", "--forcing", "x"]
    return CliRunner().invoke(cli_mod.app, [*args, *(str(e) for e in extra)])


# ---------------------------------------------------------------- the noise


def test_without_ties_nothing_changes_and_no_random_number_is_drawn():
    df = _whole()
    df["region"] = df["x"] % 5  # few values: takes no noise, and no two rows tie on both
    df["x"] = np.random.default_rng(1).uniform(0, 30, len(df))
    ds, rng = _ds(df, forcing=["x", "region"]), np.random.default_rng(0)
    before = rng.bit_generator.state
    assert ds.break_ties(rng) is ds
    assert rng.bit_generator.state == before
    assert rng.bit_generator.seed_seq.n_children_spawned == 0
    np.testing.assert_array_equal(ds.Z_recorded, ds.Z)
    assert ds.n_tied == 0


def test_noise_fills_each_value_and_never_reaches_the_next_one():
    """Unequal gaps on purpose: one row at 10.5 must not shrink the noise of
    every other value (the scan would go blind again), and the far value 90
    must not pull the rows at 29 away from 28."""
    x = np.r_[np.repeat(np.arange(30), 40), 10.5, np.repeat(90, 40)]
    df = pd.DataFrame({"x": x, "t": np.arange(x.size) % 2, "z": x})
    ds = _ds(df, covariates=["z"])
    noisy = ds.break_ties(np.random.default_rng(3))
    new = noisy.Z[:, 0]
    assert not noisy.df.duplicated(["x"]).any()
    assert new[x == 10.5] == 10.5  # alone at its value: it stays
    values = np.unique(x)
    for a, b in zip(values[:-1], values[1:], strict=True):
        assert new[x == a].max() < (a + b) / 2 < new[x == b].min()
    assert np.ptp(new[x == 5]) > 0.8  # the whole gap, not a tiny shift
    assert np.mean((new[x == 29] > 28.5) & (new[x == 29] < 29)) > 0.3
    # Only the forcing column of the copy moves; the recorded values survive.
    np.testing.assert_array_equal(noisy.Z_recorded[:, 0], x)
    np.testing.assert_array_equal(noisy.df["z"], x)
    np.testing.assert_array_equal(ds.Z[:, 0], x)
    assert noisy.n_tied == x.size - 1
    # Same generator state, or the recorded seed: the same noise again.
    np.testing.assert_array_equal(new, ds.break_ties(np.random.default_rng(3)).Z[:, 0])
    np.testing.assert_array_equal(new, ds.break_ties(noisy.noise_seed).Z[:, 0])


def test_noise_leaves_other_random_numbers_alone():
    """The noise has its own stream, so a column without ties gets the same
    p-value whether or not another column of the file has ties."""
    ds, rng, plain = _ds(_whole()), np.random.default_rng(5), np.random.default_rng(5)
    ds.break_ties(rng)
    assert rng.random() == plain.random()


def test_columns_with_few_values_get_no_noise():
    """With few values a slope and a jump look the same: a yes/no column or five
    regions must not become a 'running variable' through noise."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"age": rng.integers(20, 70, 500), "female": rng.integers(0, 2, 500),
                       "region": rng.integers(0, 5, 500), "t": rng.integers(0, 2, 500)})
    both = _ds(df, forcing=["age", "female"]).break_ties(rng)
    assert set(both.df["female"]) == {0, 1}
    assert not both.df.duplicated(["age", "female"]).any()
    region = _ds(df, forcing=["region"]).break_ties(rng)
    np.testing.assert_array_equal(region.Z, region.Z_recorded)
    assert region.n_tied == 500


def test_whole_numbers_get_noise_next_to_a_continuous_column_too():
    df = _whole()
    df["wage"] = np.random.default_rng(1).normal(size=len(df))
    noisy = _ds(df, forcing=["x", "wage"]).break_ties(0)
    assert noisy.df["x"].is_unique and noisy.n_tied == len(df)
    pd.testing.assert_series_equal(noisy.df["wage"], df["wage"])


# ---------------------------------------------------------------- the scan


def test_scan_counts_the_centers_it_could_not_cut():
    ds = _ds(_whole())
    assert lord3_scan(ds, k=20).n_uncut > 200  # mixed treatment, but no cut possible
    assert lord3_scan(ds.break_ties(np.random.default_rng(0)), k=20).n_uncut <= 2


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_discover_finds_the_cutoff_in_whole_numbers(seed):
    rec = discover(_ds(_whole(seed=seed), "y"), rng=np.random.default_rng(seed),
                   budget=BUDGET).configs[0]
    assert rec.status == "scanned", rec.error
    assert rec.p_value == pytest.approx(0.05)
    assert rec.summary["center_z"][0] in (CUT - 1, CUT)
    shown = [d["center_z"][0] for d in rec.summary["top_discoveries"]]
    assert all(float(v).is_integer() for v in shown)  # recorded values, not noisy ones
    assert np.isfinite(rec.summary["density_p"])
    ties = dict(rec.summary["ties"])
    assert ties.pop("n_uncut") <= 2
    assert isinstance(ties.pop("noise_seed"), int)
    assert ties == {"n_tied_rows": 600, "noise_in": ["x"], "n_centers": 600,
                    "inconclusive": None}


def test_every_step_reads_the_same_noisy_values(monkeypatch):
    seen = []

    def spy(name):
        real = getattr(discover_mod, name)

        def wrapped(ds, *args, **kwargs):
            seen.append((name, ds.Z.copy()))
            return real(ds, *args, **kwargs)

        monkeypatch.setattr(discover_mod, name, wrapped)

    steps = ("lord3_scan", "randomization_test", "placebo_tests", "density_test",
             "local_2sls", "wald_estimate")
    for name in steps:
        spy(name)
    ds = _ds(_whole(n=300), "y")
    discover(ds, rng=np.random.default_rng(0), budget={"k": 20, "q": 1})
    assert [name for name, _ in seen] == list(steps)
    assert not np.array_equal(seen[0][1], ds.Z)
    for _, z in seen[1:]:
        np.testing.assert_array_equal(z, seen[0][1])


def test_sorted_file_of_pure_noise_is_not_significant_more_often():
    """Coin-flip treatment, 20 rows per value, file sorted by value and then by
    treatment. The file order used to decide which tied rows were neighbors:
    all six files were 'significant'."""
    hits = 0
    for seed in range(6):
        rng = np.random.default_rng([400, seed, 5])
        df = pd.DataFrame({"x": rng.integers(0, 20, 400), "t": rng.integers(0, 2, 400)})
        df = df.sort_values(["x", "t"]).reset_index(drop=True)
        rec = discover(_ds(df), rng=np.random.default_rng(seed), budget={"k": 50, "q": 19})
        hits += rec.configs[0].p_value <= 0.05
    assert hits <= 2


def test_valid_whole_number_designs_do_not_look_manipulated():
    """A sharp rule at 20 and nobody sorting around it. The empty bins between
    whole numbers used to be read as manipulation in 10 of these 15 files."""
    p = []
    for seed in range(15):
        rng = np.random.default_rng([300, seed])
        x = rng.integers(0, 40, 400)
        df = pd.DataFrame({"x": x, "t": (x >= 20).astype(int)})
        rec = discover(_ds(df), rng=rng, budget={"k": 50, "q": 1}).configs[0]
        p.append(rec.summary["density_p"])
    assert np.isfinite(p).all()
    assert np.sum(np.asarray(p) <= 0.05) <= 3


def test_whole_numbers_searched_with_a_second_column_in_a_larger_file():
    """200 rows per whole number plus a continuous column: no two rows tie on
    both, but 50 neighbors still share three or four whole numbers. Without
    noise 8 of 20 valid designs look manipulated and the jump loses a third of
    its score."""
    def best(ds, centers):
        d = lord3_scan(ds, k=50, centers=centers).discoveries[0]
        return density_test(ds, d).p_value, d.llr

    p, gain = [], []
    for seed in range(20):
        df = _whole(n=6000, seed=seed)
        df["wage"] = np.random.default_rng([seed, 1]).normal(size=len(df))
        ds = _ds(df, forcing=["x", "wage"])
        near = np.flatnonzero(df["x"].isin([CUT - 1, CUT]))[:40]
        (p_noisy, llr), (_, llr_recorded) = best(ds.break_ties(seed), near), best(ds, near)
        p.append(p_noisy)
        gain.append(llr / llr_recorded)
    assert np.sum(np.asarray(p) <= 0.05) <= 3
    assert np.median(gain) > 1.2


# ---------------------------------------------------------------- the effect step


def _hand_made_cut():
    """Ten rows each at 59, 60 and 61, cut below 60: one value on the left."""
    rng = np.random.default_rng(0)
    x = np.repeat([59, 60, 61], 10)
    t = np.tile([0, 0, 0, 0, 1], 6)
    t[10:] = 1 - t[10:]
    df = pd.DataFrame({"x": x, "t": t, "y": 5.0 * t + rng.normal(size=30)})
    d = Discovery(center_index=10, k=30, llr=1.0, normal=np.array([1.0]),
                  members=np.arange(30), group1=x >= 60)
    return _ds(df, "y"), d


def test_2sls_with_one_value_on_a_side_is_nan_with_a_reason():
    """It used to raise 'instruments collinear with controls'."""
    ds, d = _hand_made_cut()
    est = local_2sls(ds, d)
    assert np.isnan([est.tau, est.se, *est.ci, est.first_stage_jump, est.first_stage_t]).all()
    assert est.weak_instrument
    assert est.n_used == 30
    assert "one value" in est.reason
    wald = wald_estimate(ds, d)
    assert wald.reason is None
    assert wald.ci[0] < 5.0 < wald.ci[1]


def test_2sls_needs_two_distances_not_two_different_rows():
    """59-year-old women and men are different rows at the same distance from a
    cut by age: still one value on that side."""
    ds, d = _hand_made_cut()
    df = ds.df.assign(female=np.tile([0, 1], 15))
    two = _ds(df, "y", forcing=["x", "female"])
    d.normal = np.array([1.0, 0.0])
    assert "one value" in local_2sls(two, d).reason
    slanted = np.array([12, 5]) / 13  # now women and men differ in distance
    d.normal, d.group1 = slanted, (two.Z_std - two.Z_std[10]) @ slanted >= 0
    assert np.isfinite(local_2sls(two, d).se)


def test_noise_cannot_stand_in_for_a_slope():
    """After break_ties every value is different, but a side with one RECORDED
    value still has no slope: 2SLS stays empty and says why, Wald stays."""
    rec = discover(_ds(_whole(n=1200), "y"), rng=np.random.default_rng(0),
                   budget=BUDGET).configs[0]
    two, wald = rec.summary["effects"]["2sls"], rec.summary["effects"]["wald"]
    assert np.isnan(two["tau"])
    assert "one value" in two["reason"]
    assert "reason" not in wald
    assert wald["tau"] == pytest.approx(5.0, abs=1.5)
    # The paper draft and the brief print the reason, not "weak IV".
    row_2sls, row_wald = _effects_rows("rdd", rec.summary["effects"])
    assert "one value" in row_2sls["flags"]
    assert "one value" not in row_wald["flags"]


def test_an_error_in_the_effect_step_keeps_the_scan(monkeypatch):
    def boom(ds, d):
        raise ValueError("effect step broke")

    monkeypatch.setattr(discover_mod, "local_2sls", boom)
    rec = discover(_ds(_whole(), "y"), rng=np.random.default_rng(0), budget=BUDGET).configs[0]
    assert rec.status == "scanned"
    assert rec.p_value == pytest.approx(0.05)
    assert rec.summary["effects"] == {"error": "effect step broke"}
    # Without a row the report would claim that there was no outcome column.
    assert [r["flags"] for r in _effects_rows("rdd", rec.summary["effects"])] == [
        "effect step broke"
    ]


# ---------------------------------------------------------------- the command line


def test_cli_discover_ends_normally_and_reports_the_ties(tmp_path):
    _whole(n=1200).to_csv(tmp_path / "d.csv", index=False)
    r = _run(tmp_path / "d.csv", "--k", 30, "--q", 19, "--out", tmp_path / "out")
    assert r.exit_code == 0, r.output
    res = json.loads((tmp_path / "out" / "results.json").read_text())
    assert res["scan"]["p_value"] == pytest.approx(0.05)
    assert res["discoveries"][0]["center_z"][0] in (CUT - 1, CUT)
    assert res["ties"]["n_tied_rows"] == 1200 and res["ties"]["n_uncut"] <= 2
    assert res["effects"]["2sls"]["tau"] is None
    assert "one value" in res["effects"]["2sls"]["reason"]
    assert res["effects"]["wald"]["tau"] == pytest.approx(5.0, abs=1.5)
    assert "1200 of 1200 rows" in r.output
    assert "could not be cut" in r.output
    assert "one value" in r.output and "Wald tau=" in r.output


def test_cli_discover_saves_the_scan_before_the_effect_step(tmp_path, monkeypatch):
    def boom(ds, d):
        raise RuntimeError("effect step broke")

    monkeypatch.setattr(cli_mod, "local_2sls", boom)
    _whole().to_csv(tmp_path / "d.csv", index=False)
    r = _run(tmp_path / "d.csv", "--k", 30, "--q", 19, "--out", tmp_path / "out")
    assert r.exit_code != 0
    assert "scan p=0.050" in r.output
    res = json.loads((tmp_path / "out" / "results.json").read_text())
    assert res["scan"]["p_value"] == pytest.approx(0.05)
    assert res["discoveries"] and res["effects"] == {}


def test_cli_discover_without_ties_gives_the_old_numbers(tmp_path):
    """Reference numbers written by natex before this fix."""
    rng = np.random.default_rng(42)
    x, c = rng.uniform(0, 30, 300), rng.normal(size=300)
    t = (rng.random(300) < np.where(x >= 15, 0.9, 0.1)).astype(int)
    y = 5.0 * t + 0.05 * x + rng.normal(size=300)
    pd.DataFrame({"x": x, "t": t, "y": y, "c": c}).to_csv(tmp_path / "d.csv", index=False)
    r = _run(tmp_path / "d.csv", "--k", 30, "--q", 19, "--out", tmp_path / "out")
    assert r.exit_code == 0, r.output
    res = json.loads((tmp_path / "out" / "results.json").read_text())
    assert list(res) == ["params", "scan", "discoveries", "validation", "effects"]
    assert list(res["effects"]["2sls"]) == ["tau", "se", "ci", "first_stage_t", "weak_instrument"]
    got = [res["scan"]["p_value"], res["scan"]["observed_max_llr"],
           res["discoveries"][0]["center_z"][0], res["validation"]["placebo_holm"]["c"],
           res["validation"]["density_p"], res["effects"]["2sls"]["tau"],
           res["effects"]["2sls"]["se"], res["effects"]["wald"]["tau"]]
    assert got == pytest.approx([
        0.05, 15.908159539749906, 14.819724577335569, 0.5756007658292533,
        0.5752896335581917, 4.782956395463742, 0.5195486745720773, 4.946967100321463,
    ], rel=1e-9)
    assert [line.split("=")[0].split(":")[0] for line in r.output.splitlines()] == [
        "model", "top center (raw z)", "placebo passed", "2SLS tau", "results",
    ]


def test_cli_names_tied_values_when_nothing_can_be_cut(tmp_path):
    """Five values, 120 rows each. The old message blamed neighborhoods with
    only treated or only untreated rows, which was wrong."""
    _whole(values=5, cut=2).to_csv(tmp_path / "d.csv", index=False)
    r = _run(tmp_path / "d.csv", "--k", 30, "--q", 19, "--out", tmp_path / "out")
    assert r.exit_code == 1
    assert "no scoreable neighborhood" in r.output
    assert "could not be cut" in r.output
    assert "x has only 5 different values" in r.output


def test_cli_debias_uses_whole_numbers(tmp_path):
    _whole(n=1200).to_csv(tmp_path / "d.csv", index=False)
    r = _run(tmp_path / "d.csv", "--k", 20, "--k-prime", 200, "--grid", 4,
             "--out", tmp_path / "out", command="debias")
    assert r.exit_code == 0, r.output
    res = json.loads((tmp_path / "out" / "dee_result.json").read_text())
    assert res["experiments"], r.output
    assert res["experiments"][0]["center_z"][0] in (CUT - 1, CUT)
    assert res["experiments"][0]["tau"] == pytest.approx(5.0, abs=1.5)
    assert [q[0] for q in res["grid"]["query"]] == pytest.approx([0, 29 / 3, 58 / 3, 29])
    assert res["ties"]["noise_in"] == ["x"] and res["ties"]["inconclusive"] is None


def test_cli_says_inconclusive_and_so_do_the_drafts(tmp_path):
    """Twelve values take no noise. With a large k most neighborhoods can be cut,
    so there is a p-value, but a slope and a jump look the same."""
    _whole(n=600, values=12, cut=6).to_csv(tmp_path / "d.csv", index=False)
    r = _run(tmp_path / "d.csv", "--k", 200, "--q", 19, "--out", tmp_path)
    assert r.exit_code == 0, r.output
    reason = json.loads((tmp_path / "results.json").read_text())["ties"]["inconclusive"]
    assert "x has only 12 different values" in reason
    assert f"inconclusive: {reason}" in r.output
    for draft in ("paper", "brief"):
        before = set(tmp_path.rglob("*.md"))
        made = CliRunner().invoke(cli_mod.app, [draft, "--bundle", str(tmp_path)])
        assert made.exit_code == 0, made.output
        new = set(tmp_path.rglob("*.md")) - before
        assert any(f"inconclusive: {reason}" in p.read_text() for p in new), draft


# ---------------------------------------------------------------- the survey


def test_survey_calls_a_whole_number_design_credible(tmp_path):
    fam = survey(_whole()[["x", "t"]], rng=np.random.default_rng(0), out_dir=tmp_path,
                 budget=BUDGET).families["rdd"]
    assert fam.status == "credible", (fam.reason, fam.error)
    assert fam.diagnostics["ties"]["n_tied_rows"] == 600
    assert fam.diagnostics["best_candidate"]["forcing"] == ["x"]


def test_survey_figure_shows_the_reported_scan(monkeypatch, tmp_path):
    """The figure step scans again. With the recorded noise seed it sees the
    same values as the reported scan, and it draws the recorded ones."""
    figures_mod = importlib.import_module("natex.survey.figures")
    drawn = {}
    monkeypatch.setattr(figures_mod.report_figures, "discovery_scatter",
                        lambda z, llr, **kw: drawn.update(z=z, llr=llr, top=kw["top_centers"]))
    monkeypatch.setattr(figures_mod.report_figures, "density_hist", lambda *a, **kw: None)
    monkeypatch.setattr(figures_mod, "_record", lambda *a: None)
    ds = _ds(_whole())
    rep = discover(ds, rng=np.random.default_rng(0), budget=BUDGET)
    rec = rep.configs[0]
    art = {"ds": ds, "report": rep, "k": BUDGET["k"], "degree": 1,
           "rng": np.random.default_rng(99), "summary": rec.summary}
    assert figures_mod._render_rdd(art, tmp_path, {}) is None  # no chart left out
    assert drawn["llr"][0] == pytest.approx(rec.llr, rel=1e-12)
    assert drawn["top"][0].tolist() == rec.summary["center_z"]
    assert (drawn["z"] == np.round(drawn["z"])).all()


@pytest.mark.parametrize("p", [0.01, 0.6])
def test_survey_is_inconclusive_when_ties_hid_the_cuts(monkeypatch, tmp_path, p):
    """Neither 'credible' nor 'null' for a scan that could not look."""
    reason = "400 of 600 neighborhoods could not be cut"
    two = {"tau": np.nan, "se": np.nan, "ci": [np.nan, np.nan], "reason": "only one value"}
    best = SimpleNamespace(
        p_value=p, llr=5.0,
        summary={"placebo_passed": True, "placebo_holm": {}, "density_p": 0.5,
                 "effects": {"2sls": two},
                 "ties": {"n_tied_rows": 600, "n_centers": 600, "n_uncut": 400,
                          "inconclusive": reason}},
        candidate=SimpleNamespace(model_dump=lambda: {"design": "rdd"}, treatment="t"),
    )
    rep = SimpleNamespace(searched={"n_scanned": 1}, best=lambda: best, configs=[])
    monkeypatch.setattr(runner_mod, "discover", lambda *a, **k: rep)
    monkeypatch.setattr(runner_mod, "_rdd_dataset", lambda *a: _ds(_whole()))
    monkeypatch.setattr(runner_mod, "_outcome_candidates", lambda *a: [])
    monkeypatch.setattr(runner_mod, "_declared_outcomes", lambda *a: set())
    monkeypatch.setattr(runner_mod, "_mechanical_step_column", lambda *a: None)
    intake = SimpleNamespace(search_plan=SimpleNamespace(budget={}), profile=None)
    fam = runner_mod._run_rdd(None, intake, None, None, None, np.random.default_rng(0),
                              tmp_path, {})
    assert (fam.status, fam.reason) == ("inconclusive", reason)
    assert fam.diagnostics["effect_2sls"] == "only one value"


# ---------------------------------------------------------------- direct calls


def test_density_test_needs_more_than_a_few_values():
    """A direct call on recorded whole numbers: 30 rows on 3 values leave most of
    the 20 bins empty by construction, so there is nothing to test."""
    ds, d = _hand_made_cut()
    rep = density_test(ds, d)
    assert np.isnan([rep.p_value, rep.theta, rep.se]).all()
    assert "3 different values" in rep.note
