import ast
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from natex.cli import _finish_discover, app
from natex.data.registry import REGISTRY
from natex.data.spec import Dataset
from natex.data.synthetic import make_synthetic
from natex.data.synthetic_did import make_did_synthetic
from natex.discover import discover as run_discover
from natex.report.bundle import ResultsBundle
from natex.report.paper import render_paper
from natex.report.research_brief import research_brief


def test_every_command_has_help_text():
    """Every row of the `natex --help` Commands table carries a non-empty
    description (convention pin — a command docstring's first line becomes
    the row text), and `discover --help` names the LoRD3 scan."""
    output = CliRunner().invoke(app, ["--help"]).output
    tail = output[output.index("Commands") :]
    rows: dict[str, str] = {}
    for line in tail.splitlines():
        m = re.match(r"^[│|]?\s{1,3}([a-z][a-z0-9-]+)\s*(.*)$", line)
        if m:
            rows[m.group(1)] = m.group(2).rstrip("│| ").strip()
    assert len(rows) >= 9, f"help parser lost commands: {sorted(rows)}"
    for name, desc in sorted(rows.items()):
        assert desc, f"command {name!r} has no help text in `natex --help`"
    assert "LoRD3" in CliRunner().invoke(app, ["discover", "--help"]).output


def test_every_option_has_help_text():
    """F-C2: every ``typer.Option(...)`` in the CLI carries non-empty help
    text, so no option row in ``<command> --help`` is a bare ``[required]`` or
    an undocumented default (positional arguments are out of scope)."""
    src = (Path(__file__).resolve().parents[1] / "src" / "natex" / "cli.py").read_text(
        encoding="utf-8"
    )
    missing = []
    for node in ast.walk(ast.parse(src)):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "Option"
            and getattr(node.func.value, "id", None) == "typer"
        ):
            helps = [k.value for k in node.keywords if k.arg == "help"]
            empty = helps and isinstance(helps[0], ast.Constant) and not helps[0].value
            if not helps or empty:
                missing.append(node.lineno)
    assert not missing, f"typer.Option without help= at src/natex/cli.py lines {missing}"


def _exam_csv(root):
    """A grant from 70 points on that raises grades by 0.8, beside text and an empty column."""
    rng = np.random.default_rng(0)
    score = rng.uniform(40, 100, 300)
    grant = (score >= 70).astype(int)
    path = root / "exam.csv"
    pd.DataFrame({
        "score": score, "grant": grant, "gpa": 0.8 * grant + rng.normal(0, 0.5, 300),
        "label": [f"q{i}" for i in range(300)], "empty": np.nan,
    }).to_csv(path, index=False)
    return path


@pytest.mark.parametrize("extra", [[], ["--forcing", "score"], ["--covariates", "score"]],
                         ids=["all columns", "named running variable", "limited table"])
def test_discover_gives_the_verdict_of_the_survey(extra, tmp_path):
    out = tmp_path / "out"
    result = CliRunner().invoke(
        app, ["discover", str(_exam_csv(tmp_path)), "--treatment", "grant", "--outcome", "gpa",
              "--seed", "0", "--out", str(out), *extra])
    assert result.exit_code == 0, result.output
    assert "credible: grant jumps at score = 70 (0% just below, 100% just above); gpa is " in (
        " ".join(result.output.split()))
    report = json.loads((out / "discover_report.json").read_text())
    assert report["status"] == "credible" and report["designs"][0]["cutoff"] == 70
    assert "gpa" in (out / "discover_report.md").read_text()
    bundle = json.loads((out / "results.json").read_text())
    best = bundle["configs"][bundle["best_index"]]
    assert best["candidate"]["treatment"] == "grant"
    assert best["summary"]["effects_by_outcome"]["gpa"]["2sls"]["tau"] == pytest.approx(0.8, abs=.4)
    assert bundle["params"]["treatment"] == "grant"


@pytest.mark.parametrize("command", [
    ["discover"], ["discover", "--design", "lord3", "--q", "9"], ["debias", "--grid", "3"]],
    ids=["discover", "lord3", "debias"])
def test_a_treatment_in_words_is_read_like_one_in_numbers(command, tmp_path):
    """discover found "only 0 complete rows" and said nothing; the others stopped with
    "could not convert string to float: 'granted'"."""
    numbers = _exam_csv(tmp_path)
    df = pd.read_csv(numbers).assign(
        school=np.array(["north", "south", "west"])[np.arange(300) % 3]
    )
    df.to_csv(numbers, index=False)
    words = tmp_path / "words.csv"
    df.assign(grant=df["grant"].map({1: "granted", 0: "refused"})).to_csv(words, index=False)

    def run(path, treatment="grant", forcing="score"):
        done = CliRunner().invoke(
            app, [command[0], str(path), *command[1:], "--treatment", treatment, "--outcome",
                  "gpa", "--forcing", forcing, "--out", str(tmp_path / "out")])
        return done.exit_code, " ".join(done.output.split()).replace("grant = granted", "grant")

    assert run(words) == run(numbers) and run(words)[0] == 0
    for wrong, why in ((["school"], "name one, for example 'school = north'"),
                       (["label"], "label is text, and none of its values is frequent"),
                       (["empty"], "empty has no value"), (["grant", "label"], "numeric")):
        code, said = run(words, *wrong)
        assert code == 2 and why in said, said


def test_discover_says_which_number_counts_as_yes(tmp_path):
    """With 1 for yes and 2 for no, "grant drops at score = 70 (100% just below)" is about those
    without a grant."""
    path = _exam_csv(tmp_path)
    df = pd.read_csv(path)
    df.assign(grant=2 - df["grant"]).to_csv(path, index=False)
    done = CliRunner().invoke(app, ["discover", str(path), "--treatment", "grant", "--outcome",
                                    "gpa", "--forcing", "score", "--out", str(tmp_path / "out")])
    said = "In grant the value 2 counts as yes and 1 as no."
    assert said in " ".join(done.output.split()), done.output
    assert said in json.loads((tmp_path / "out" / "discover_report.json").read_text())["reason"]


def test_discover_says_why_nothing_could_be_tested(tmp_path):
    done = CliRunner().invoke(app, ["discover", str(_exam_csv(tmp_path)), "--treatment", "grant",
                                    "--outcome", "gpa", "--forcing", "empty", "--out",
                                    str(tmp_path)])
    assert done.exit_code == 1 and "only 0 complete rows (need 20)" in done.output
    assert "discover_report.json" in done.output


def test_discover_names_missing_columns(tmp_path):
    result = CliRunner().invoke(
        app, ["discover", str(_exam_csv(tmp_path)), "--treatment", "grand",
              "--out", str(tmp_path / "out")])
    assert result.exit_code == 2 and "grand" in result.output


def test_discover_lord3_end_to_end(tmp_path):
    ds, _ = make_synthetic(n=500, zeta=4.0, kind="real", rng=np.random.default_rng(0))
    csv = tmp_path / "d.csv"
    ds.df.to_csv(csv, index=False)
    runner = CliRunner()
    result = runner.invoke(
        app,
        ["discover", str(csv), "--design", "lord3", "--treatment", "T", "--outcome", "y",
         "--k", "25", "--q", "9", "--seed", "0", "--out", str(tmp_path / "out")],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads((tmp_path / "out" / "results.json").read_text())
    assert payload["scan"]["model"] == "normal"
    assert 0.0 < payload["scan"]["p_value"] <= 1.0
    assert len(payload["discoveries"]) > 0
    assert payload["effects"]["2sls"]["tau"] is not None


def _write_fake_test_score(root, n=30):
    """Minimal fake of the MDRC test-score CSV (columns only; row count differs)."""
    rng = np.random.default_rng(0)
    cols = [
        "ID", "gender", "sped", "frlunch", "esol", "black", "white", "hispanic",
        "asian", "age", "pretest", "cutoff", "treat", "posttest",
    ]
    df = pd.DataFrame({c: rng.integers(0, 2, n) for c in cols})
    df["pretest"] = rng.integers(170, 268, n)
    df["treat"] = (df["pretest"] < 215).astype(int)
    path = root / "test_score_2012" / "RDD_Guide_Dataset_0.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def test_datasets_lists_all_with_fake_root(tmp_path):
    """`natex datasets` on a root holding only the fake test-score CSV: 6 lines,
    one found, five missing with their fetch-instruction (source) text; exit 0."""
    _write_fake_test_score(tmp_path)
    runner = CliRunner()
    result = runner.invoke(app, ["datasets", "--root", str(tmp_path)])
    assert result.exit_code == 0, result.output
    lines = [ln for ln in result.output.splitlines() if ln.strip()]
    assert len(lines) == 6
    assert sum("found" in ln for ln in lines) == 1
    assert sum("missing" in ln for ln in lines) == 5
    found_line = next(ln for ln in lines if "found" in ln)
    assert "test_score_2012" in found_line
    for name in ("academic_probation", "ed_visits", "inpatient_visits",
                 "egger_koethenbuerger", "prop99"):
        line = next(ln for ln in lines if ln.startswith(name))
        assert "missing" in line
        assert REGISTRY[name].source in line


def test_discover_coarse_smoke(tmp_path):
    """--coarse writes the section-6b coverage block into results.json."""
    ds, _ = make_synthetic(n=800, zeta=4.0, kind="real", rng=np.random.default_rng(0))
    csv = tmp_path / "d.csv"
    ds.df.to_csv(csv, index=False)
    runner = CliRunner()
    result = runner.invoke(
        app,
        ["discover", str(csv), "--design", "lord3", "--treatment", "T", "--outcome", "y",
         "--k", "25", "--q", "9", "--seed", "0", "--coarse", "--n-coarse", "200",
         "--out", str(tmp_path / "out")],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads((tmp_path / "out" / "results.json").read_text())
    coarse = payload["coarse"]
    assert 0.0 < coarse["frac_centers_scanned"] <= 1.0
    assert coarse["n_coarse"] == 200
    assert coarse["k"] == 25
    p = payload["scan"]["p_value"]
    assert p is not None and 0.0 < p <= 1.0
    assert payload["params"]["coarse"] is True


def test_issue_21_cli_coarse_uses_procedure_matched_replicas(tmp_path, monkeypatch):
    """Issue #21, CLI wiring: `discover --coarse` must calibrate the
    coarse-to-fine observed statistic with coarse-to-fine replicas."""
    import natex.cli as cli_mod

    captured = {}
    real = cli_mod.randomization_test

    def spy(ds, res, **kw):
        captured["search"] = kw.get("search")
        return real(ds, res, **kw)

    monkeypatch.setattr(cli_mod, "randomization_test", spy)
    ds, _ = make_synthetic(n=400, zeta=4.0, kind="real", rng=np.random.default_rng(0))
    csv = tmp_path / "d.csv"
    ds.df.to_csv(csv, index=False)
    result = CliRunner().invoke(
        app,
        ["discover", str(csv), "--design", "lord3", "--treatment", "T", "--outcome", "y",
         "--k", "25", "--q", "9", "--seed", "0", "--coarse", "--n-coarse", "100",
         "--out", str(tmp_path / "out")],
    )
    assert result.exit_code == 0, result.output
    assert callable(captured["search"])


def test_discover_did_smoke(tmp_path):
    """--design did: full scan + validation + three-control effects payload.

    DGP seed 1 is a config where the seeded scan recovers the planted subset
    exactly (nonempty subset_values, non-NaN effects), so the payload checks
    exercise the non-degenerate path.
    """
    ds, _ = make_did_synthetic(n=400, d=2, V=3, zeta=8.0, rng=np.random.default_rng(1))
    csv = tmp_path / "did.csv"
    ds.df.to_csv(csv, index=False)
    runner = CliRunner()
    result = runner.invoke(
        app,
        ["discover", str(csv), "--design", "did", "--treatment", "theta",
         "--outcome", "y", "--time", "t", "--q", "9", "--restarts", "2",
         "--windows", "4", "--seed", "0", "--out", str(tmp_path / "out")],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads((tmp_path / "out" / "results.json").read_text())
    did = payload["did"]
    top = did["discoveries"][0]
    assert isinstance(top["t0"], float)
    assert isinstance(top["llr"], float)
    assert isinstance(top["subset_values"], dict)
    p = did["scan"]["p_value"]
    assert 0.0 < p <= 1.0
    assert set(did["effects"]) == {"dd", "synthetic", "gess"}
    for block in did["effects"].values():
        assert {"tau", "se", "p", "pre_mse", "dose"} <= set(block)
        assert isinstance(block["tau"], float)  # non-null: recovered subset
        assert 0.0 < block["p"] <= 1.0
    # spec 6b obligation: the bundle always reports what was searched.
    searched = did["searched"]
    assert searched["windows"] == [4.0]
    assert searched["restarts"] == 2
    assert searched["method"] == "single_delta"
    assert searched["model"] == "normal"
    assert searched["dims"] == ["x0", "x1"]
    assert searched["bin_counts"] == {"x0": 3, "x1": 3}
    assert "validation" in did


def test_issue_29_rdd_params_record_roles(tmp_path):
    """Issue #29: the plain rdd results.json params must record the run's
    treatment/outcome/forcing (the RESOLVED spec forcing, so the default
    all-numeric list is persisted) — otherwise `natex paper`/`brief` render
    'rdd: — ~ …' with the treatment name lost."""
    ds, _ = make_synthetic(n=300, zeta=4.0, kind="real", rng=np.random.default_rng(0))
    csv = tmp_path / "d.csv"
    ds.df.to_csv(csv, index=False)
    result = CliRunner().invoke(
        app,
        ["discover", str(csv), "--design", "lord3", "--treatment", "T", "--outcome", "y",
         "--k", "25", "--q", "9", "--seed", "0", "--out", str(tmp_path / "out")],
    )
    assert result.exit_code == 0, result.output
    params = json.loads((tmp_path / "out" / "results.json").read_text())["params"]
    assert params["treatment"] == "T"
    assert params["outcome"] == "y"
    payload = json.loads((tmp_path / "out" / "results.json").read_text())
    assert params["forcing"] == list(payload["discoveries"][0]["forcing_influence"])


def test_issue_29_did_params_record_roles(tmp_path):
    """Issue #29, did shape: params must carry treatment/outcome/forcing
    alongside the already-persisted time/unit."""
    ds, _ = make_did_synthetic(n=400, d=2, V=3, zeta=8.0, rng=np.random.default_rng(1))
    csv = tmp_path / "did.csv"
    ds.df.to_csv(csv, index=False)
    result = CliRunner().invoke(
        app,
        ["discover", str(csv), "--design", "did", "--treatment", "theta",
         "--outcome", "y", "--time", "t", "--q", "9", "--restarts", "2",
         "--windows", "4", "--seed", "0", "--out", str(tmp_path / "out")],
    )
    assert result.exit_code == 0, result.output
    params = json.loads((tmp_path / "out" / "results.json").read_text())["params"]
    assert params["treatment"] == "theta"
    assert params["outcome"] == "y"
    assert params["forcing"] == []
    assert params["time"] == "t"


def test_issue_35_covariates_flag_restricts_rdd_scan_space(tmp_path):
    """Issue #35: covariates default to ALL non-reserved columns. An empty extra
    metric used to delete every row; now it costs none. ``--covariates`` restricts
    the scan space; the resolved covariates are recorded in params (issue-29 pattern)."""
    ds, _ = make_synthetic(n=300, zeta=4.0, kind="real", rng=np.random.default_rng(0))
    df = ds.df.copy()
    df["label"] = [f"q{i % 4}" for i in range(len(df))]  # string decoy
    df["extra_metric"] = np.nan
    csv = tmp_path / "d.csv"
    df.to_csv(csv, index=False)
    args = ["discover", str(csv), "--design", "lord3", "--treatment", "T", "--outcome", "y",
            "--k", "25", "--q", "9", "--seed", "0", "--out", str(tmp_path / "out")]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    payload = json.loads((tmp_path / "out" / "results.json").read_text())
    assert payload["params"]["covariates"] == ["x0", "x1", "label", "extra_metric"]
    result = CliRunner().invoke(app, args + ["--covariates", "x0,x1"])
    assert result.exit_code == 0, result.output
    payload = json.loads((tmp_path / "out" / "results.json").read_text())
    assert payload["params"]["covariates"] == ["x0", "x1"]
    assert payload["params"]["forcing"] == ["x0", "x1"]
    assert len(payload["discoveries"]) > 0
    assert set(payload["discoveries"][0]["forcing_influence"]) == {"x0", "x1"}


def test_issue_35_dims_flag_restricts_did_panel_dims(tmp_path):
    """Issue #35, did shape: a string quarter label silently enters the SuDDDS
    subset-search space; ``--dims`` (alias of ``--covariates``) restricts the
    panel dims."""
    ds, _ = make_did_synthetic(n=400, d=2, V=3, zeta=8.0, rng=np.random.default_rng(1))
    df = ds.df.copy()
    df["quarter_label"] = [f"Q{i % 4 + 1}" for i in range(len(df))]  # string decoy
    csv = tmp_path / "did.csv"
    df.to_csv(csv, index=False)
    args = ["discover", str(csv), "--design", "did", "--treatment", "theta",
            "--outcome", "y", "--time", "t", "--q", "9", "--restarts", "2",
            "--windows", "4", "--seed", "0", "--out", str(tmp_path / "out")]
    # without the flag the decoy becomes a scan dim — the reported silent entry
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    searched = json.loads((tmp_path / "out" / "results.json").read_text())["did"]["searched"]
    assert "quarter_label" in searched["dims"]
    result = CliRunner().invoke(app, args + ["--dims", "x0,x1"])
    assert result.exit_code == 0, result.output
    payload = json.loads((tmp_path / "out" / "results.json").read_text())
    assert payload["params"]["covariates"] == ["x0", "x1"]
    assert payload["did"]["searched"]["dims"] == ["x0", "x1"]


def test_issue_35_covariates_with_plan_exits_2(tmp_path):
    """--covariates/--dims cannot combine with --plan (the plan's prep plan
    defines the scan space); rejected loudly BEFORE the plan file is read."""
    result = CliRunner().invoke(
        app, ["discover", "--plan", str(tmp_path / "never_written.json"),
              "--covariates", "x0"],
    )
    assert result.exit_code == 2
    assert "--plan" in result.output
    assert "prep plan" in result.output or "intake" in result.output


def test_issue_34_vacuous_placebo_records_null_not_true(tmp_path):
    """Issue #34: when the only covariate is the forcing column, the placebo
    battery is vacuous — results.json must record ``placebo_passed: null``
    plus an explicit ``placebo_note`` (never ``true`` with an empty Holm dict,
    field-level indistinguishable from a real pass), and the CLI echo must not
    claim the battery passed."""
    rng = np.random.default_rng(0)
    n = 300
    z = rng.normal(size=n)
    df = pd.DataFrame({
        "z": z,
        "T": (z >= 0).astype(float),
        "y": 1.0 + 0.5 * z + 2.0 * (z >= 0) + rng.normal(scale=0.5, size=n),
    })
    csv = tmp_path / "sharp.csv"
    df.to_csv(csv, index=False)
    result = CliRunner().invoke(
        app,
        ["discover", str(csv), "--design", "lord3", "--treatment", "T", "--outcome", "y",
         "--forcing", "z", "--k", "25", "--q", "9", "--seed", "0",
         "--out", str(tmp_path / "out")],
    )
    assert result.exit_code == 0, result.output
    validation = json.loads((tmp_path / "out" / "results.json").read_text())["validation"]
    assert validation["placebo_passed"] is None
    assert validation["placebo_holm"] == {}
    assert "vacuous" in validation["placebo_note"]
    assert "placebo passed: True" not in result.output
    assert "placebo passed: — (there is no other column that could be tested)" in result.output


def test_issue_28_discover_rdd_homogeneous_neighborhoods_exit_1(tmp_path):
    """Issue #28: two well-separated treatment-homogeneous clusters make the
    audit-item-21 fast path skip every center (discoveries=[]); the CLI must
    exit 1 with a diagnostic instead of an uncaught traceback out of
    randomization_test."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "z": np.concatenate(
                [rng.normal(0.0, 1.0, 50), rng.normal(100.0, 1.0, 50)]
            ),
            "t": np.repeat([0.0, 1.0], 50),
            "y": rng.normal(0.0, 1.0, 100),
        }
    )
    csv = tmp_path / "clusters.csv"
    df.to_csv(csv, index=False)
    result = CliRunner().invoke(
        app,
        ["discover", str(csv), "--design", "lord3", "--treatment", "t", "--outcome", "y",
         "--forcing", "z", "--k", "20", "--q", "9", "--seed", "0",
         "--out", str(tmp_path / "out")],
    )
    assert result.exit_code == 1
    # clean typer.Exit, not an uncaught IndexError/ValueError traceback
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert "no scoreable neighborhood" in result.output


def _whole_marks(path, n=600, values=30):
    """Marks in whole points: help is likely from the middle on and raises the outcome by 5."""
    rng = np.random.default_rng([2026, 0])
    mark = rng.integers(0, values, n)
    helped = (rng.random(n) < np.where(mark >= values // 2, 0.95, 0.05)).astype(int)
    y = 5.0 * helped + 0.05 * mark + rng.normal(size=n)
    pd.DataFrame({"mark": mark, "helped": helped, "y": y}).to_csv(path, index=False)
    return ["--treatment", "helped", "--outcome", "y", "--forcing", "mark"]


def test_lord3_finds_a_cutoff_in_whole_numbers(tmp_path):
    """20 rows share every mark, so a neighbourhood of 30 rows had nothing to cut between."""
    args = _whole_marks(tmp_path / "d.csv")
    result = CliRunner().invoke(app, [
        "discover", str(tmp_path / "d.csv"), "--design", "lord3", *args, "--k", "30",
        "--q", "19", "--out", str(tmp_path)])
    assert result.exit_code == 0, result.output
    found = json.loads((tmp_path / "results.json").read_text())
    assert found["scan"]["p_value"] == pytest.approx(0.05)
    assert found["discoveries"][0]["center_z"][0] in (14, 15)  # as recorded
    assert found["params"]["spread"] == ["mark"]
    assert found["effects"]["2sls"]["tau"] is None
    assert "single value" in found["effects"]["2sls"]["reason"]
    assert found["effects"]["wald"]["tau"] == pytest.approx(5.0, abs=1.5)
    assert "values of mark that occur more than once were moved apart" in result.output
    assert "2SLS: one side of the cutoff has a single value" in result.output
    assert "Wald tau=" in result.output


def _three_cutoffs(path, moved=0.8, effect=2.0):
    """Help is likely from .25 to .5 and again from .75 on. Rows just above .5 moved below it."""
    rng = np.random.default_rng(11)
    z = rng.random(1600)
    cheats = (z > 0.5) & (z < 0.54) & (rng.random(z.size) < moved)
    z[cheats] = 1.0 - z[cheats]
    likely = np.where((z >= 0.25) & (z < 0.5) | (z >= 0.75), 0.9, 0.1)
    helped = (rng.random(z.size) < likely).astype(int)
    y = effect * helped + 3.0 * cheats + rng.normal(size=z.size)
    pd.DataFrame({"z": z, "helped": helped, "y": y}).to_csv(path, index=False)
    return ["discover", str(path), "--design", "lord3", "--treatment", "helped", "--outcome", "y",
            "--forcing", "z", "--k", "120"]


def test_lord3_checks_and_measures_every_place_that_stands_out(tmp_path):
    """Only the best neighbourhood was checked and measured; two more cutoffs went unmentioned,
    and the one that was shown could be the one that rows had chosen their side of."""
    args = [*_three_cutoffs(tmp_path / "d.csv"), "--q", "19", "--out", str(tmp_path)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    found = json.loads((tmp_path / "results.json").read_text())
    places = {round(4 * p["center_z"][0]) / 4: p for p in found["places"]}
    assert sorted(places) == [0.25, 0.5, 0.75] and len(found["places"]) == 3
    for cutoff, place in places.items():
        assert place["center_z"][0] == pytest.approx(cutoff, abs=0.04 if cutoff == 0.5 else 0.01)
        assert place["llr"] > found["scan"]["threshold"] and place["p_value"] == 0.05
        assert (place["left_out"] is None) == (cutoff != 0.5)
    assert "rows may have chosen their side" in places[0.5]["left_out"]
    assert not places[0.5]["validation"]["density_passed"]
    mean, single = found["effects"]["average"], [
        places[c]["effects"]["2sls"] for c in (0.25, 0.75)]
    assert mean["n_places"] == 2
    assert mean["tau"] == pytest.approx(np.mean([e["tau"] for e in single]))
    assert mean["se"] == pytest.approx(np.hypot(*(e["se"] for e in single)) / 2)
    assert abs(mean["tau"] - 2.0) < 3 * mean["se"] < 2.0
    assert "3 places stand out, no two of which share a row" in result.output
    assert "average of the 2 places that count: tau=" in result.output
    bundle = ResultsBundle.load(tmp_path)
    for page in (render_paper(bundle, "md").markdown, research_brief(bundle, tmp_path)):
        text = page.read_text(encoding="utf-8")
        assert "average of 2 places" in text and "rows may have chosen their side" in text


def test_lord3_says_when_no_place_stands_out(tmp_path):
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"z": rng.random(400), "t": rng.integers(0, 2, 400), "y": rng.random(400)})
    df.to_csv(tmp_path / "d.csv", index=False)
    for q, said in (
            ("19", "no place stands out (95% of 19 tables drawn without a cutoff score at "),
            ("9", "9 drawn tables are too few to call any place significant at 5%")):
        result = CliRunner().invoke(app, [
            "discover", str(tmp_path / "d.csv"), "--design", "lord3", "--treatment", "t",
            "--outcome", "y", "--k", "50", "--q", q, "--out", str(tmp_path)])
        assert result.exit_code == 0, result.output
        found = json.loads((tmp_path / "results.json").read_text())
        assert said in result.output and found["places"] == [] and "average" not in result.output
        assert found["discoveries"] and set(found["effects"]) == {"2sls", "wald"}
        assert "this place does not count: it does not stand out" in result.output


def test_lord3_holds_only_named_columns_constant(tmp_path):
    """The paper holds every column constant, but one that the user did not name may be a result."""
    rng = np.random.default_rng(3)
    z, income = rng.random(400), rng.normal(size=400)
    helped = (rng.random(400) < np.where(z > 0.5, 0.9, 0.1)) * 1
    y = helped + 3.0 * income + rng.normal(size=400)
    pd.DataFrame({"z": z, "helped": helped, "income": income, "y": y}).to_csv(
        tmp_path / "d.csv", index=False)
    errors = []
    for named in ([], ["--covariates", "income"]):
        result = CliRunner().invoke(app, [
            "discover", str(tmp_path / "d.csv"), "--design", "lord3", "--treatment", "helped",
            "--outcome", "y", "--forcing", "z", "--k", "100", "--q", "1", "--out", str(tmp_path),
            *named])
        assert result.exit_code == 0, result.output
        effect = json.loads((tmp_path / "results.json").read_text())["effects"]["2sls"]
        assert effect.get("held_constant") == (["income"] if named else None)
        assert ("with income held constant" in result.output) == bool(named)
        errors.append(effect["se"])
    assert errors[1] < 0.6 * errors[0]


def test_a_scan_outlives_an_error_in_its_effects(tmp_path, monkeypatch):
    def broken(ds, d):
        raise RuntimeError("no effect today")

    monkeypatch.setattr("natex.cli.wald_estimate", broken)
    args = _whole_marks(tmp_path / "d.csv", n=300)
    result = CliRunner().invoke(app, [
        "discover", str(tmp_path / "d.csv"), "--design", "lord3", *args, "--k", "30",
        "--q", "9", "--out", str(tmp_path)])
    assert result.exit_code != 0 and "scan p=" in result.output
    found = json.loads((tmp_path / "results.json").read_text())
    assert found["discoveries"] and found["effects"] == {}


def test_lord3_names_a_running_variable_with_too_few_values(tmp_path):
    """The reason was "every size-k neighborhood is treatment-homogeneous", which was wrong."""
    args = _whole_marks(tmp_path / "d.csv", values=4)
    result = CliRunner().invoke(app, [
        "discover", str(tmp_path / "d.csv"), "--design", "lord3", *args, "--k", "30",
        "--q", "9", "--out", str(tmp_path)])
    assert result.exit_code == 1 and isinstance(result.exception, SystemExit)
    assert "no scoreable neighborhood" in result.output
    assert "mark has only 4 different values" in result.output


def test_issue_10_discover_did_binary_treatment_default_model(tmp_path):
    """Issue #10: `discover --design did` on a binary treatment with the
    default --method single_delta and --model auto must not crash — the CLI
    resolves auto -> normal exactly like the plan-mode runner (405a7ae);
    an explicit --model bernoulli still raises inside suddds_scan."""
    ds, _ = make_did_synthetic(n=400, d=2, V=3, zeta=8.0, theta_kind="binary",
                               rng=np.random.default_rng(1))
    csv = tmp_path / "did.csv"
    ds.df.to_csv(csv, index=False)
    runner = CliRunner()
    result = runner.invoke(
        app,
        ["discover", str(csv), "--design", "did", "--treatment", "theta",
         "--outcome", "y", "--time", "t", "--q", "9", "--restarts", "2",
         "--windows", "4", "--seed", "0", "--out", str(tmp_path / "out")],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads((tmp_path / "out" / "results.json").read_text())
    assert payload["did"]["searched"]["model"] == "normal"
    assert payload["params"]["model"] == "normal"  # what actually ran


def test_issue_37_did_nan_randomization_p_prints_refusal(tmp_path):
    """Issue #37: on a few-profile panel the tau randomization test correctly
    refuses (p = NaN, < 5 usable placebos), but the CLI printed a bare
    'dd tau=... p=nan' with no hint. The echo must name the refusal and the
    manual placebo-in-space remedy, and results.json must record the reason.

    DGP: d=1, V=4 with a single planted profile leaves a pool of 3 placebo
    profiles < 5 minimum, so the refusal is structural (seed 0 pinned; the
    scan recovers the planted subset and effects are finite)."""
    ds, _ = make_did_synthetic(n=200, d=1, V=4, zeta=8.0, s_dims=1, s_values=1,
                               rng=np.random.default_rng(0))
    csv = tmp_path / "did.csv"
    ds.df.to_csv(csv, index=False)
    result = CliRunner().invoke(
        app,
        ["discover", str(csv), "--design", "did", "--treatment", "theta",
         "--outcome", "y", "--time", "t", "--q", "9", "--restarts", "2",
         "--windows", "4", "--seed", "0", "--out", str(tmp_path / "out")],
    )
    assert result.exit_code == 0, result.output
    assert "p=nan" not in result.output
    assert "randomization test refused" in result.output
    assert "usable placebos" in result.output
    assert "run a manual placebo-in-space battery" in result.output
    dd = json.loads((tmp_path / "out" / "results.json").read_text())["did"]["effects"]["dd"]
    assert dd["p"] is None  # NaN -> JSON null (house rule), never a fake number
    assert "only 3 usable placebos" in dd["p_refusal"]


@pytest.mark.parametrize("first", ["", "person"])
@pytest.mark.parametrize("unit", [None, "id"])
def test_discover_did_names_the_regions_and_not_the_rows(first, unit, tmp_path):
    """Take-up rises in three of 12 regions, and the file is sorted by region. With the row number
    that pandas saves, the treated group was "Unnamed: 0: 149.875", the first quarter of the
    file. 1,200 names ended in an OverflowError, and so did a panel that has ids and names."""
    rng, years = np.random.default_rng(1), np.arange(2000, 2012)
    who = np.arange(1200) if unit is None else np.repeat(np.arange(1100), 4)
    region = np.sort(rng.integers(0, 12, who.max() + 1))[who]
    year = rng.choice(years, 1200) if unit is None else np.tile(years[4:8], 1100)
    d = pd.DataFrame({"region": [f"r{i:02d}" for i in region], "year": year})
    d["training"] = (rng.random(len(d)) < 0.2 + 0.6 * ((region < 3) & (year >= 2006))).astype(int)
    if unit is not None:
        d.insert(0, "id", who)
    if first:
        d.insert(0, first, [f"p{i:05d}" for i in rng.permutation(5000)[who]])
    d.to_csv(tmp_path / "people.csv", index=not first)
    result = CliRunner().invoke(app, [
        "discover", str(tmp_path / "people.csv"), "--design", "did", "--treatment", "training",
        "--time", "year", *(["--unit", unit] if unit else []), "--q", "9", "--seed", "0",
        "--out", str(tmp_path / "out")])
    assert result.exit_code == 0, result.output
    top = json.loads((tmp_path / "out" / "results.json").read_text())["did"]["discoveries"][0]
    assert (top["subset_values"], top["t0"]) == ({"region": ["r00", "r01", "r02"]}, 2006)


@pytest.mark.parametrize("column", ["post", "era", None])
@pytest.mark.parametrize("group", ["region", "state"])
def test_discover_did_is_not_stopped_by_a_column_that_tells_the_period(group, column, tmp_path):
    """8 of 24 states start a law that adds 3, and "post" or "era" changes in the same year.
    Without --unit the command ended in "sigma2 must be finite and > 0"."""
    rng = np.random.default_rng(0)
    unit, year = np.repeat(np.arange(24), 12), np.tile(np.arange(2000, 2012), 24)
    late, law = year >= 2006, (unit < 8) & (year >= 2006)
    size = 4 if group == "region" else 1
    d = pd.DataFrame({group: [f"g{u // size:02d}" for u in unit], "year": year, "law": law * 1,
                      "sales": rng.normal(0, 2, 24)[unit] + 3 * law + rng.normal(size=288)})
    if column is not None:
        d[column] = late * 1 if column == "post" else np.where(late, "new", "old")
    d.to_csv(tmp_path / "law.csv", index=False)
    result = CliRunner().invoke(app, [
        "discover", str(tmp_path / "law.csv"), "--design", "did", "--treatment", "law",
        "--outcome", "sales", "--time", "year", "--q", "9", "--seed", "0",
        "--out", str(tmp_path / "out")])
    assert result.exit_code == 0, result.output
    did = json.loads((tmp_path / "out" / "results.json").read_text())["did"]
    assert did["discoveries"][0]["subset_values"] == {group: sorted(set(d.loc[law, group]))}
    assert did["discoveries"][0]["t0"] == 2006
    assert did["effects"]["dd"]["tau"] == pytest.approx(3.0, abs=1.0)


@pytest.mark.parametrize("column, given, degree", [
    ("law", [], 0), ("dose", [], 1), ("law", ["--degree", "1"], 1), ("dose", ["--degree", "0"], 0)])
def test_discover_did_fits_no_trend_to_a_yes_no_treatment(column, given, degree, tmp_path):
    """A yes/no policy moves only by the step that is searched. The command fitted a trend as
    well, unlike natex.discover and the survey, which takes part of the step away."""
    rng, csv, out = np.random.default_rng(0), tmp_path / "laws.csv", tmp_path / "out"
    state, year = np.repeat(np.arange(12), 16), np.tile(np.arange(2001, 2017), 12)
    share = 0.05 + 0.9 * ((state < 3) & (year >= 2009))
    pd.DataFrame({"state": [f"s{i:02d}" for i in state], "year": year,
                  "law": (rng.random(192) < share) * 1,
                  "dose": 9 * share + rng.normal(size=192)}).to_csv(csv, index=False)
    result = CliRunner().invoke(app, [
        "discover", str(csv), "--design", "did", "--treatment", column, "--covariates", "state",
        "--time", "year", "--unit", "state", "--q", "4", "--out", str(out), *given])
    assert result.exit_code == 0, result.output
    results = json.loads((out / "results.json").read_text())
    top = results["did"]["discoveries"][0]
    assert results["params"]["degree"] == degree
    assert (top["subset_values"], top["t0"]) == ({"state": ["s00", "s01", "s02"]}, 2009)


@pytest.mark.parametrize("ends", [False, True])
def test_discover_did_reports_the_effect_of_having_the_policy(ends, tmp_path):
    """8 of 24 states start, or end, a law that adds 3. The command and the paper reported -3 for
    the law that ended, and called the states that lost it treated."""
    pytest.importorskip("jinja2")
    rng = np.random.default_rng(0)
    unit, year = np.repeat(np.arange(24), 12), np.tile(np.arange(2000, 2012), 24)
    law = (unit < 8) & (year >= 2006)
    law = ~law if ends else law
    csv, out = tmp_path / "law.csv", tmp_path / "out"
    pd.DataFrame({
        "state": [f"s{u:02d}" for u in unit], "year": year, "law": law * 1,
        "region": np.where(unit < 8, "east", "west"),
        "sales": rng.normal(0, 2, 24)[unit] + 0.3 * year + 3 * law + rng.normal(size=288),
    }).to_csv(csv, index=False)
    result = CliRunner().invoke(app, [
        "discover", str(csv), "--design", "did", "--treatment", "law", "--outcome", "sales",
        "--time", "year", "--unit", "state", "--q", "9", "--seed", "0", "--out", str(out)])
    assert result.exit_code == 0, result.output
    did = json.loads((out / "results.json").read_text())["did"]
    assert did["discoveries"][0]["subset_values"] == {"region": ["east"]}
    for block in did["effects"].values():
        assert block["tau"] == pytest.approx(3.0, abs=0.6)
        assert block["dose"] == (pytest.approx(-1.0) if ends else None)
    assert ("tau is the effect per unit of law, which changed by -1" in result.output) == ends
    for command, page in (("paper", out / "paper" / "paper.md"), ("brief", None)):
        result = CliRunner().invoke(app, [command, "--bundle", str(out)])
        assert result.exit_code == 0, result.output
        text = (page or next(out.rglob("research-brief.md"))).read_text(encoding="utf-8")
        text = text[text.index("## Results" if page else "## Discovered designs"):]
        assert "Group whose treatment changed: region in {east}" in text
        assert ("per unit of the treatment, which changed by -1" in text) == ends
        # Each state switches once, so the p-value of the search is counted, not simulated.
        assert "exact" in text and "never an exact test" not in text
        assert "Monte Carlo p =" not in text and "MC p-value =" not in text


@pytest.mark.parametrize("shared", [0.0, 2.0])
def test_discover_did_says_when_it_is_not_clear_who_changed(shared, tmp_path):
    """A dose jumps by 3 in four of 16 states. With good and bad years of that size for everybody
    it looks the same as a fall in the twelve others, and one of the two was simply named."""
    pytest.importorskip("jinja2")
    rng, csv, out = np.random.default_rng(0), tmp_path / "doses.csv", tmp_path / "out"
    state, year = np.repeat(np.arange(16), 20), np.tile(np.arange(2000, 2020), 16)
    pd.DataFrame({"state": [f"s{i:02d}" for i in state], "year": year, "dose": (
        rng.normal(0, 3, 16)[state] + shared * rng.normal(size=20)[year - 2000]
        + 3.0 * ((state < 4) & (year >= 2010)) + rng.normal(size=320))}).to_csv(csv, index=False)
    result = CliRunner().invoke(app, [
        "discover", str(csv), "--design", "did", "--treatment", "dose", "--time", "year",
        "--unit", "state", "--q", "9", "--seed", "0", "--out", str(out)])
    assert result.exit_code == 0, result.output
    checks = json.loads((out / "results.json").read_text())["did"]["validation"]
    assert checks["side_passed"] is (shared == 0)
    assert ("side" in checks["check_notes"]) == bool(shared)
    assert ("not clear who changed: the treatment moved by" in result.output) == bool(shared)
    open_still = (f"anticipation check passed (an earlier move of up to "
                  f"{checks['early_move']['possible']:.3g} cannot be ruled out; the move at the "
                  f"date was {checks['early_move']['change']:.3g})")
    assert 0.5 < checks["early_move"]["possible"] < 3 and open_still in result.output
    for command, page in (("paper", out / "paper" / "paper.md"), ("brief", None)):
        assert CliRunner().invoke(app, [command, "--bundle", str(out)]).exit_code == 0
        text = (page or next(out.rglob("research-brief.md"))).read_text(encoding="utf-8")
        assert ("or all the others the other way round (not clear)" in text) == bool(shared)


def test_discover_did_names_a_single_unit_without_a_p_value(tmp_path, capsys):
    """Its change stays in all draws of the simulation test, so p = .4 would look like a no."""
    pytest.importorskip("jinja2")
    rng, csv = np.random.default_rng(0), tmp_path / "doses.csv"
    state, year = np.repeat(np.arange(14), 18), np.tile(np.arange(2000, 2018), 14)
    pd.DataFrame({"state": [f"s{i:02d}" for i in state], "year": year,
                  "dose": rng.normal(0, 3, 14)[state] + rng.normal(size=252)
                  + 8.0 * ((state == 0) & (year >= 2004))}).to_csv(csv, index=False)
    result = CliRunner().invoke(app, [
        "discover", str(csv), "--design", "did", "--treatment", "dose", "--time", "year",
        "--unit", "state", "--q", "19", "--seed", "0", "--out", str(tmp_path / "direct")])
    assert result.exit_code == 0, result.output
    ds = Dataset.from_csv(csv, treatment="dose", outcome=None, time="year", unit="state")
    rep = run_discover(ds, design="did", rng=rng, budget={"q": 19})
    capsys.readouterr()
    _finish_discover(rep, tmp_path / "plan", ds, None, 0)  # the last words of --plan
    for out, said in (("direct", result.output), ("plan", capsys.readouterr().out)):
        assert "named, not tested: only one unit changed" in said and "p=nan" not in said
        for page, file in (("paper", "paper.md"), ("brief", "research-brief.md")):
            done = CliRunner().invoke(app, [page, "--bundle", str(tmp_path / out)])
            assert done.exit_code == 0, done.output
            text = next((tmp_path / out).rglob(file)).read_text(encoding="utf-8")
            assert "named, not tested: only one unit changed" in text


def test_discover_did_prints_no_p_value_of_zero(tmp_path):
    """Eight of twelve states get a law in the same year. Chance does that once in 1e42 times, and
    the command said p=0.000."""
    (state, year), csv = np.divmod(np.arange(240), 20), tmp_path / "laws.csv"
    east = state < 8
    pd.DataFrame({"state": [f"s{i:02d}" for i in state], "side": np.where(east, "east", "west"),
                  "year": 2000 + year, "law": (east & (year >= 10)) * 1}).to_csv(csv, index=False)
    said = CliRunner().invoke(app, [
        "discover", str(csv), "--design", "did", "--treatment", "law", "--time", "year",
        "--unit", "state", "--q", "19", "--seed", "0", "--out", str(tmp_path / "out")]).output
    assert re.search(r"scan p=\d\.\d+e-\d\d", said), said


def test_discover_did_says_which_columns_could_not_describe_the_group(tmp_path):
    pytest.importorskip("jinja2")
    rng, csv, out = np.random.default_rng(0), tmp_path / "stops.csv", tmp_path / "out"
    county, year = np.repeat(np.arange(20), 12), np.tile(np.arange(2000, 2012), 20)
    pd.DataFrame({"county": [f"c{i:02d}" for i in county], "year": year,
                  "region": np.where(county < 6, "north", "south"),
                  "share": rng.normal(size=240) + 5.0 * ((county < 6) & (year >= 2006)),
                  "search_basis": rng.choice(["consent", "warrant"], 240),
                  "sheriff": np.where(county == 3, None, "yes"),
                  "note": [f"entry {i}" for i in range(240)]}).to_csv(csv, index=False)
    result = CliRunner().invoke(app, [
        "discover", str(csv), "--design", "did", "--treatment", "share", "--time", "year",
        "--unit", "county", "--q", "4", "--seed", "0", "--out", str(out)])
    assert result.exit_code == 0, result.output
    said = "not used to describe the group, because "
    for why in ("the values change within a unit: search_basis, note",
                "some values are missing: sheriff"):
        assert said + why in result.output
    searched = json.loads((out / "results.json").read_text())["did"]["searched"]
    assert set(searched["left_out"]) == {"search_basis", "note", "sheriff"} and searched["complete"]
    assert CliRunner().invoke(app, ["paper", "--bundle", str(out)]).exit_code == 0
    assert said[1:] in (out / "paper" / "paper.md").read_text(encoding="utf-8")


def test_discover_did_says_that_a_column_is_the_treatment_in_other_words(tmp_path):
    """The reason was "the values name single rows or tell the time", which is not so."""
    rng, csv = np.random.default_rng(0), tmp_path / "people.csv"
    town, year = rng.integers(0, 6, 1200), rng.integers(2000, 2008, 1200)
    drug = rng.random(1200) < np.where((town < 2) & (year >= 2004), 0.9, 0.2)
    pd.DataFrame({"town": [f"t{i}" for i in town], "year": year, "drug": drug * 1,
                  "arm": np.where(drug, "drug", "placebo")}).to_csv(csv, index=False)
    result = CliRunner().invoke(app, [
        "discover", str(csv), "--design", "did", "--treatment", "drug", "--time", "year",
        "--q", "4", "--seed", "0", "--out", str(tmp_path / "out")])
    assert result.exit_code == 0, result.output
    assert "not used to describe the group, because it is drug in other words: arm" in result.output


def test_discover_did_says_when_it_could_not_try_every_group(tmp_path):
    """Three columns of 16 values can describe more groups than anybody can try. Random starts
    took over without a word, and "nothing found" looked like a complete answer."""
    pytest.importorskip("jinja2")
    rng, csv, out = np.random.default_rng(0), tmp_path / "doses.csv", tmp_path / "out"
    shop, year = np.repeat(np.arange(48), 8), np.tile(np.arange(2000, 2008), 48)
    table = pd.DataFrame({"shop": [f"s{i:02d}" for i in shop], "year": year,
                          "dose": rng.normal(size=384) + 4.0 * ((shop < 6) & (year >= 2004)),
                          **{c: [f"{c}{v:02d}" for v in rng.permutation(48)[shop] % 16]
                             for c in ("chain", "town", "owner")}})
    for few, columns in ((False, "chain,town,owner,shop"), (True, "chain,shop")):
        table.to_csv(csv, index=False)
        result = CliRunner().invoke(app, [
            "discover", str(csv), "--design", "did", "--treatment", "dose", "--time", "year",
            "--unit", "shop", "--covariates", columns, "--q", "4", "--seed", "0",
            "--out", str(out)])
        assert result.exit_code == 0, result.output
        searched = json.loads((out / "results.json").read_text())["did"]["searched"]
        assert searched["complete"] is few and len(searched["notes"]) == (not few)
        words = "search not complete: chain, town, owner can describe too many groups"
        assert (words in result.output) == (not few)
        for command, page in (("paper", out / "paper" / "paper.md"), ("brief", None)):
            assert CliRunner().invoke(app, [command, "--bundle", str(out)]).exit_code == 0
            text = (page or next(out.rglob("research-brief.md"))).read_text(encoding="utf-8")
            assert (words[1:] in text) == (not few)


@pytest.mark.parametrize("units, moved_in", [(False, True), (False, False), (True, False)])
def test_did_asks_whether_the_mix_of_a_group_jumps_at_its_date(tmp_path, units, moved_in):
    """New people every year, and help from 2005 on in the north. If women move there at the same
    time, the share of women jumps there and nowhere else. The test existed but was never run."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"year": rng.integers(2000, 2010, 3000),
                       "region": rng.choice(["north", "east", "south", "west"], 3000),
                       "sex": rng.choice(["m", "f"], 3000), "age": rng.choice(list("123"), 3000)})
    after = (df["region"] == "north") & (df["year"] >= 2005)
    if moved_in:
        df.loc[after & (rng.random(3000) < 0.5), "sex"] = "f"
    df["help"], df["wage"] = 3.0 * after + rng.normal(size=3000), rng.normal(size=3000)
    named = [] if not units else ["--unit", "region"]
    df.to_csv(tmp_path / "d.csv", index=False)
    done = CliRunner().invoke(app, [
        "discover", str(tmp_path / "d.csv"), "--design", "did", "--treatment", "help",
        "--outcome", "wage", "--time", "year", "--q", "19", "--out", str(tmp_path), *named])
    assert done.exit_code == 0, done.output
    checks = json.loads((tmp_path / "results.json").read_text())["did"]["validation"]
    said = ("placebo check failed (at the date the group's share of rows with sex = f jumps, "
            "unlike in other groups)")
    bundle = ResultsBundle.load(tmp_path)
    paper, brief = render_paper(bundle, "md").markdown, research_brief(bundle, tmp_path)
    if units:  # what describes a unit never changes
        assert "placebo check" not in done.output and "placebo_passed" not in checks
        assert "Mix of the rows" not in paper.read_text(encoding="utf-8")
        return
    assert checks["placebo_passed"] == (not moved_in)
    assert (checks["placebo_p_holm"]["sex"] <= 0.05) == moved_in
    assert (said if moved_in else "placebo check passed") in done.output
    assert ("failed (at the date" in paper.read_text(encoding="utf-8")) == moved_in
    assert ("placebo check failed" in brief.read_text(encoding="utf-8")) == moved_in


def test_a_did_check_without_a_p_value_says_why(tmp_path):
    """One year before the law: no earlier jump can be looked for. The command said "None" and
    the paper showed a dash."""
    pytest.importorskip("jinja2")
    unit, year = np.repeat(np.arange(24), 6), np.tile(np.arange(2005, 2011), 24)
    law = (unit < 8) & (year >= 2006)
    csv, out = tmp_path / "law.csv", tmp_path / "out"
    pd.DataFrame(
        {
            "state": [f"s{u:02d}" for u in unit],
            "year": year,
            "law": law * 1,
            "region": np.where(unit < 8, "east", "west"),
            "sales": 3 * law + np.random.default_rng(0).normal(size=144),
        }
    ).to_csv(csv, index=False)
    result = CliRunner().invoke(app, [
        "discover", str(csv), "--design", "did", "--treatment", "law", "--outcome", "sales",
        "--time", "year", "--unit", "state", "--q", "9", "--out", str(out)])
    assert result.exit_code == 0, result.output
    why = "could not be computed (fewer than two periods before the date)"
    assert f"anticipation check {why}" in result.output
    for command, page in (("paper", out / "paper" / "paper.md"), ("brief", None)):
        assert CliRunner().invoke(app, [command, "--bundle", str(out)]).exit_code == 0
        text = (page or next(out.rglob("research-brief.md"))).read_text(encoding="utf-8")
        assert why in text and "omposition check" in text


@pytest.mark.parametrize("design, given, said", [
    ("did", "--windows abc", "--windows takes numbers with commas between them, got 'abc'"),
    ("did", "--windows -3", "every window must be a finite positive width, got -3.0"),
    ("did", "--restarts 0", "restarts must be >= 1, got 0"),
    ("did", "--degree -1", "degree must be >= 0, got -1"),
    ("did", "--q 0", "Q must be >= 1, got 0"),
    ("did", "--method best", "method must be one of"),
    ("did", "--model bernoulli", "requires model='normal'"),
    ("lord3", "--k 900", "k must satisfy 2 <= k <= n (240 scan rows); got k=900"),
    ("lord3", "--k 1", "k must satisfy 2 <= k <= n"),
    ("lord3", "--q 0", "Q must be >= 1, got 0"),
    ("lord3", "--degree 0", "--degree must be at least 1 for lord3, got 0"),
])
def test_an_option_that_a_search_cannot_use_ends_in_a_sentence(design, given, said, tmp_path):
    """It ended in a traceback."""
    rng, csv = np.random.default_rng(0), tmp_path / "laws.csv"
    state, year = np.repeat(np.arange(20), 12), np.tile(np.arange(2000, 2012), 20)
    pd.DataFrame({"state": [f"s{i:02d}" for i in state], "year": year, "age": rng.random(240),
                  "law": (rng.random(240) < 0.1 + 0.8 * ((state < 6) & (year >= 2006))) * 1,
                  }).to_csv(csv, index=False)
    panel = ["--time", "year", "--unit", "state", "--covariates", "state"]
    result = CliRunner().invoke(app, [
        "discover", str(csv), "--design", design, "--treatment", "law", "--q", "1",
        *(panel if design == "did" else ["--k", "50"]), *given.split(), "--out", str(tmp_path)])
    assert result.exit_code == 2 and isinstance(result.exception, SystemExit), result.output
    assert said in result.output


def test_discover_says_why_a_configuration_could_not_be_tested(tmp_path):
    """"scanned 2/3 configs" left open what was missing about the third."""
    rng = np.random.default_rng(0)
    a, b = rng.random((2, 300))
    pd.DataFrame({"a": a, "b": b, "t": ((a > 0.5) ^ (rng.random(300) < 0.1)) * 1}).to_csv(
        tmp_path / "t.csv", index=False)
    res = CliRunner().invoke(app, ["discover", str(tmp_path / "t.csv"), "--treatment", "t",
                                   "--k", "400", "--out", str(tmp_path)])
    assert "scanned 2/3 configs" in res.output
    assert "1 could not be tested: only 300 complete rows for a joint search" in res.output


@pytest.mark.parametrize("years, columns, said", [
    (1, ["--unit", "state"], "there is only one period, so nothing has a before and an after"),
    (10, [], "no group whose law changed differently from the others'"),
    (10, ["--unit", "state"], "no group whose law changed differently from the others'"),
])
def test_discover_did_with_nothing_to_compare_says_so(years, columns, said, tmp_path):
    """One period; no column that describes a group; a law that no state ever changed."""
    state, year = np.repeat(np.arange(12), years), np.tile(np.arange(2000, 2000 + years), 12)
    table = pd.DataFrame({"state": [f"s{i:02d}" for i in state], "year": year,
                          "law": (state < 4) * 1})
    table[["year", "law", *columns[1:]]].to_csv(tmp_path / "laws.csv", index=False)
    result = CliRunner().invoke(app, [
        "discover", str(tmp_path / "laws.csv"), "--design", "did", "--treatment", "law",
        "--time", "year", "--q", "9", "--out", str(tmp_path), *columns])
    assert result.exit_code in (1, 2) and isinstance(result.exception, SystemExit), result.output
    assert said in result.output


def test_lord3_without_a_running_variable_says_so(tmp_path):
    rng = np.random.default_rng(0)
    pd.DataFrame({"town": rng.choice(list("abc"), 90), "law": rng.integers(0, 2, 90)}).to_csv(
        tmp_path / "d.csv", index=False)
    result = CliRunner().invoke(app, [
        "discover", str(tmp_path / "d.csv"), "--design", "lord3", "--treatment", "law",
        "--out", str(tmp_path)])
    assert result.exit_code == 2 and isinstance(result.exception, SystemExit), result.output
    assert "no numeric column besides the treatment to look for a cutoff in" in result.output


def test_lord3_says_why_the_rows_beside_a_cutoff_cannot_be_counted(tmp_path):
    """The command said "density p: nan"."""
    rng = np.random.default_rng(0)
    pd.DataFrame({"age": rng.random(45), "law": rng.integers(0, 2, 45)}).to_csv(
        tmp_path / "d.csv", index=False)
    result = CliRunner().invoke(app, [
        "discover", str(tmp_path / "d.csv"), "--design", "lord3", "--treatment", "law", "--k", "20",
        "--q", "1", "--out", str(tmp_path)])
    assert result.exit_code == 0, result.output
    note = "too few rows or distinct values to count them"
    assert f"density p: — ({note})" in result.output
    found = json.loads((tmp_path / "results.json").read_text())["validation"]
    assert found["density_p"] is None and found["density_note"] == note


def test_discover_did_requires_time(tmp_path):
    """--design did without --time: nonzero exit, message names --time."""
    ds, _ = make_did_synthetic(n=50, d=2, V=3, zeta=8.0, rng=np.random.default_rng(0))
    csv = tmp_path / "did.csv"
    ds.df.to_csv(csv, index=False)
    runner = CliRunner()
    result = runner.invoke(
        app,
        ["discover", str(csv), "--design", "did", "--treatment", "theta",
         "--out", str(tmp_path / "out")],
    )
    assert result.exit_code != 0
    assert "--time" in result.output


def test_import_surface_matplotlib_free():
    """New DiD exports importable from natex; module import stays matplotlib-free."""
    code = (
        "import sys, natex\n"
        "from natex import (suddds_scan, SuDDDSResult, DiDDiscovery, build_panel,\n"
        "                   make_did_synthetic, did_effect)\n"
        "assert 'matplotlib' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_debias_smoke(tmp_path):
    """`natex debias` end to end on a tiny constant-surfaces DEE DGP.

    n=1000 forces small pipeline knobs (the scan sizes k'=250 experiments by
    default): k'=120 / t_side=12 / m_prime=10 yield >= 3 places with a clear jump
    at seed 0, where 88% follow the first rule; other places say nothing about
    the effect and are left out. Asserts the plan's contract: exit 0, JSON payload
    with weights/experiments/grid/diagnostics, finite grid arrays (the _clean
    helper maps non-finite floats to None), and w_debias in [0, 1].
    """
    from natex.data.synthetic_dee import make_dee_synthetic

    ds, _ = make_dee_synthetic(
        n=1000, constant_surfaces=(2.0, 3.0), type_probs=(0.04, 0.88, 0.04, 0.04),
        rng=np.random.default_rng(0),
    )
    csv = tmp_path / "dee.csv"
    ds.df.to_csv(csv, index=False)
    runner = CliRunner()
    result = runner.invoke(
        app,
        ["debias", str(csv), "--treatment", "D", "--outcome", "y",
         "--k", "50", "--m-prime", "10", "--k-prime", "120", "--t-side", "12",
         "--grid", "5", "--seed", "0", "--out", str(tmp_path / "out")],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads((tmp_path / "out" / "dee_result.json").read_text())
    assert {"params", "weights", "experiments", "grid", "diagnostics"} <= set(payload)
    w = payload["weights"]["w_debias"]
    assert w is not None and 0.0 <= w <= 1.0
    assert payload["weights"]["strategy"] == "stacking"
    assert payload["diagnostics"]["n_experiments_used"] >= 3
    exps = payload["experiments"]
    assert len(exps) >= 3
    for e in exps:
        assert {"center_z", "llr", "tau", "se", "first_stage_t",
                "weak_instrument", "n_members", "used"} <= set(e)
        assert not e["weak_instrument"]
    grid = payload["grid"]
    assert len(grid["query"]) == 25  # 5x5 lattice over the 2 forcing dims
    assert all(v is not None for v in grid["cate_raw"])
    for key in ("cate_debiased", "cate_direct", "mixture"):
        for stat in ("mean", "sd"):
            vals = grid[key][stat]
            assert len(vals) == 25
            assert all(v is not None for v in vals), f"{key}.{stat} not finite"
    assert payload["params"]["m_prime_used"] == 20  # 10 candidates from each half of the rows
    average = payload["average"]
    assert average["ci_low"] < average["effect"] < average["ci_high"]
    assert min(average["debiased"], average["direct"]) <= average["effect"]
    assert average["effect"] <= max(average["debiased"], average["direct"])


def test_debias_measures_places_along_whole_numbers(tmp_path):
    """Not one place was measured, and the message was "only 0 usable experiments"."""
    args = _whole_marks(tmp_path / "d.csv", n=1200)
    result = CliRunner().invoke(app, [
        "debias", str(tmp_path / "d.csv"), *args, "--k", "20", "--k-prime", "200",
        "--m-prime", "25", "--grid", "4", "--out", str(tmp_path)])
    assert result.exit_code == 0, result.output
    found = json.loads((tmp_path / "dee_result.json").read_text())
    beside = [e for e in found["experiments"] if e["center_z"][0] in (14, 15)]
    assert beside and beside[0]["tau"] == pytest.approx(5.0, abs=1.5)
    assert found["params"]["spread"] == ["mark"]
    assert [q[0] for q in found["grid"]["query"]] == pytest.approx([0, 29 / 3, 58 / 3, 29])


def test_debias_with_many_forcing_columns_asks_at_the_rows(tmp_path):
    """30 points in each of 3 directions would be 27,000; the rows are enough."""
    rng = np.random.default_rng(3)
    x, trait = rng.normal(size=(1500, 3)), rng.normal(size=1500)
    df = pd.DataFrame(x, columns=["x0", "x1", "x2"])
    df["treated"] = (3.4 * (x[:, 0] > 0) - 1.7 + trait > 0).astype(int)
    df["y"] = df["treated"] + trait
    df.to_csv(tmp_path / "wide.csv", index=False)
    result = CliRunner().invoke(
        app, ["debias", str(tmp_path / "wide.csv"), "--treatment", "treated", "--outcome", "y",
              "--k", "40", "--k-prime", "150", "--t-side", "12", "--m-prime", "10",
              "--grid", "30", "--out", str(tmp_path / "out")])
    assert result.exit_code == 0, result.output
    said = " ".join(result.output.split())
    assert ("30 points in each of 3 columns would be too many, so predictions are made for "
            "rows") in said
    grid = json.loads((tmp_path / "out" / "dee_result.json").read_text())["grid"]
    rows = {tuple(row) for row in x.round(9)}
    assert np.shape(grid["query"]) == (500, 3) and all(
        tuple(np.round(q, 9)) in rows for q in grid["query"])
    assert np.isfinite([grid["mixture"]["mean"], grid["cate_raw"]]).all()


def test_debias_requires_outcome(tmp_path):
    """debias without --outcome: nonzero exit, message names --outcome."""
    from natex.data.synthetic_dee import make_dee_synthetic

    ds, _ = make_dee_synthetic(
        n=100, constant_surfaces=(2.0, 3.0), rng=np.random.default_rng(0)
    )
    csv = tmp_path / "dee.csv"
    ds.df.to_csv(csv, index=False)
    runner = CliRunner()
    result = runner.invoke(app, ["debias", str(csv), "--treatment", "D"])
    assert result.exit_code != 0
    assert "--outcome" in result.output


def test_discover_degree_passthrough(tmp_path):
    """--degree 2 runs end to end and is recorded in results.json params."""
    ds, _ = make_synthetic(n=400, zeta=4.0, kind="real", rng=np.random.default_rng(1))
    csv = tmp_path / "d.csv"
    ds.df.to_csv(csv, index=False)
    runner = CliRunner()
    result = runner.invoke(
        app,
        ["discover", str(csv), "--design", "lord3", "--treatment", "T", "--outcome", "y",
         "--k", "25", "--q", "9", "--seed", "0", "--degree", "2",
         "--out", str(tmp_path / "out")],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads((tmp_path / "out" / "results.json").read_text())
    assert payload["params"]["degree"] == 2


def test_discover_did_fallback_inference_flag(tmp_path):
    """Issue #55: --fallback-inference validates, records in params, and is
    inert when the placebo test runs normally."""
    ds, _ = make_did_synthetic(n=400, d=2, V=3, zeta=8.0, rng=np.random.default_rng(1))
    csv = tmp_path / "did.csv"
    ds.df.to_csv(csv, index=False)
    runner = CliRunner()
    base = [
        "discover", str(csv), "--design", "did", "--treatment", "theta",
        "--outcome", "y", "--time", "t", "--q", "9", "--restarts", "2",
        "--windows", "4", "--seed", "0",
    ]

    bad = runner.invoke(
        app, [*base, "--fallback-inference", "bootstrap", "--out", str(tmp_path / "bad")]
    )
    assert bad.exit_code == 2
    assert "bootstrap" in bad.output

    ok = runner.invoke(
        app,
        [*base, "--fallback-inference", "permutation", "--out", str(tmp_path / "ok")],
    )
    assert ok.exit_code == 0, ok.output
    payload = json.loads((tmp_path / "ok" / "results.json").read_text())
    assert payload["params"]["fallback_inference"] == "permutation"
    for effect in payload["did"]["effects"].values():
        # Either the placebo test ran (no fallback keys) or the refusal and
        # its fallback stamp travel together.
        assert ("fallback_inference" in effect) == ("p_refusal" in effect)
