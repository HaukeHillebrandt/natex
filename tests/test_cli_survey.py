"""CLI ``natex survey`` + seeded determinism (phase survey task 9).

Contract under test: one command runs the search and all seven families. It prints
what the search found, best first, then the verdict of every family with its whole
reason, then the paths of the report and of ``survey.json``; exit 0 whenever
survey.json was written (failed families are a recorded outcome, not a CLI
failure). ``--cutoff/--threshold COL=VALUE`` and ``--instrument COL`` parse in
the CLI (malformed pair -> exit 2 naming the offending item) and reach the
applicability layer, asserted from survey.json. Same CSV/seed/flags => equal
survey.json payloads after dropping every ``created`` key and rewriting the
out-dir prefixes; a different seed changes at least one key_numbers value
(guards against accidentally seed-independent statistics). Unknown --backend
exits 2 via ``_make_backend``.

Stochastic assertions: determinism is bitwise under a fixed seed. The
different-seed check needs a statistic that actually moves with the seed: with
the plain synthetic CSV every executed number happens to be seed-pinned (the
scan llr is deterministic, rdd p sits at the replica ceiling, and the plugin
lasso refuses the weak x1 instrument, leaving only split-size constants), so
the determinism fixture adds two strong constructed instruments, iv1 and iv2 —
then the iv family's F/tau/partial_r2 ride on the honest split, drawn from the
family sub-generator, that picks among them. One instrument alone would not
do: it is not picked from anything, so the family uses all rows and gives the
same answer for every seed.
"""

import json

import numpy as np
import pandas as pd
import typer
from typer.testing import CliRunner

from natex.cli import app
from natex.data.synthetic import make_synthetic
from natex.survey.registry import FAMILY_ORDER

runner = CliRunner()

_FAST = ["--q", "9", "--k", "25", "--replicas", "19", "--workers", "1"]  # small test budget


def _write_synthetic_csv(root):
    """make_synthetic(n=300) binary-treatment CSV with a decoy binary column
    'holiday' inserted BEFORE T (recipe from tests/test_cli_study.py)."""
    ds, _ = make_synthetic(
        n=300, px=3, pz=2, zeta=6.0, kind="binary", rng=np.random.default_rng(0)
    )
    df = ds.df.copy()
    df.insert(df.columns.get_loc("T"), "holiday",
              np.random.default_rng(1).integers(0, 2, len(df)))
    path = root / "synthetic.csv"
    df.to_csv(path, index=False)
    return path


def test_cli_survey_smoke(tmp_path):
    csv = _write_synthetic_csv(tmp_path)
    out = tmp_path / "out"
    result = runner.invoke(
        app, ["survey", str(csv), "--seed", "0", *_FAST, "--out", str(out)]
    )
    assert result.exit_code == 0, result.output

    # one verdict per family with its whole reason, which used to stop after 70 characters
    lines = result.output.splitlines()
    survey = json.loads((out / "survey.json").read_text("utf-8"))
    said = " ".join(result.output.split())
    for name in FAMILY_ORDER:
        fam_lines = [ln for ln in lines if ln.startswith(f"{name:<10}")]
        assert len(fam_lines) == 1, f"expected one {name} verdict line:\n{result.output}"
        fam = survey["families"][name]
        assert f"{name} {fam['status']} {' '.join(fam['reason'].split())}" in said
    assert max(map(len, lines[1:-2])) <= 110
    assert "questions asked" in lines[0]  # the search comes first
    assert f"report: {out / 'report.html'}" in result.output
    assert f"survey: {out / 'survey.json'}" in result.output

    assert (out / "survey.json").exists()
    assert (out / "report.md").exists()
    assert (out / "families").is_dir()
    assert (out / "intake").is_dir()


def test_cli_survey_declared_flags(tmp_path):
    csv = _write_synthetic_csv(tmp_path)
    out = tmp_path / "out"
    result = runner.invoke(
        app,
        ["survey", str(csv), "--seed", "0", *_FAST, "--out", str(out),
         "--cutoff", "x0=0.5", "--threshold", "x0=0.5", "--instrument", "x1"],
    )
    assert result.exit_code == 0, result.output
    saved = json.loads((out / "survey.json").read_text())
    fams = saved["families"]

    # Declared inputs flipped the heuristics (needs_input -> applicable) ...
    for name in ("kink", "iv", "bunching"):
        assert fams[name]["applicability"]["heuristic"]["status"] == "applicable"
    # ... and the values themselves reached the family runners.
    assert fams["kink"]["diagnostics"]["cutoffs"] == {"x0": 0.5}
    assert fams["bunching"]["diagnostics"]["per_threshold"]["x0"]["threshold"] == 0.5
    assert fams["iv"]["diagnostics"]["pool"] == ["x1"]


def test_cli_survey_bad_cutoff(tmp_path):
    csv = _write_synthetic_csv(tmp_path)
    out = tmp_path / "out"
    result = runner.invoke(
        app, ["survey", str(csv), "--cutoff", "z:2", "--out", str(out)]
    )
    assert result.exit_code == 2
    assert "z:2" in result.output
    assert not (out / "survey.json").exists()


def _normalized_payload(path, out_dir):
    """survey.json payload with every ``created`` key dropped and the run's
    out-dir prefix rewritten to ``<out>`` in every string (plan task 9)."""

    def walk(obj):
        if isinstance(obj, dict):
            return {k: walk(v) for k, v in obj.items() if k != "created"}
        if isinstance(obj, list):
            return [walk(v) for v in obj]
        if isinstance(obj, str):
            return obj.replace(str(out_dir), "<out>")
        return obj

    return walk(json.loads(path.read_text()))


def _key_numbers(payload):
    return {n: f["key_numbers"] for n, f in payload["families"].items()}


def test_cli_survey_deterministic(tmp_path):
    # Two strong constructed instruments for T: picked at every seed, and their
    # estimates ride on the rng-drawn honest split (module docstring).
    ds, _ = make_synthetic(
        n=300, px=3, pz=2, zeta=6.0, kind="binary", rng=np.random.default_rng(0)
    )
    df = ds.df.copy()
    df["iv1"] = 2.0 * df["T"] + np.random.default_rng(2).normal(0, 0.5, len(df))
    df["iv2"] = df["T"] + np.random.default_rng(3).normal(0, 0.5, len(df))
    csv = tmp_path / "synthetic_iv.csv"
    df.to_csv(csv, index=False)
    flags = [*_FAST, "--instrument", "iv1", "--instrument", "iv2"]
    outs = {}
    for label, seed in (("a", 0), ("b", 0), ("c", 1)):
        out = tmp_path / label
        res = runner.invoke(
            app, ["survey", str(csv), "--seed", str(seed), *flags, "--out", str(out)]
        )
        assert res.exit_code == 0, res.output
        outs[label] = _normalized_payload(out / "survey.json", out)

    # Same CSV/seed/flags -> identical payloads across different out dirs.
    assert outs["a"] == outs["b"]
    # A different seed moves at least one key number.
    assert _key_numbers(outs["a"]) != _key_numbers(outs["c"])
    assert outs["c"]["seed"] == 1


def test_cli_survey_unknown_backend(tmp_path):
    csv = _write_synthetic_csv(tmp_path)
    result = runner.invoke(
        app, ["survey", str(csv), "--backend", "bogus", "--out", str(tmp_path / "out")]
    )
    assert result.exit_code == 2
    assert "bogus" in result.output
    assert not (tmp_path / "out" / "survey.json").exists()


def test_cli_survey_takes_one_value_of_a_category_as_the_treatment(tmp_path, monkeypatch):
    """The file has a column tier; "tier = gold" is made when it is read."""
    rng = np.random.default_rng(0)
    csv, asked = tmp_path / "customers.csv", []
    pd.DataFrame({"points": rng.normal(size=90), "tier": rng.choice(["basic", "silver", "gold"], 90)}
                 ).to_csv(csv, index=False)

    def stop(*args, treatment, **kwargs):
        asked.append(treatment)
        raise typer.Exit

    monkeypatch.setattr("natex.cli.run_survey", stop)
    assert runner.invoke(app, ["survey", str(csv), "--treatment", "tier = gold"]).exit_code == 0
    refused = runner.invoke(app, ["survey", str(csv), "--treatment", "tier = bronze"])
    assert refused.exit_code == 2 and "no column 'tier = bronze'" in refused.output
    assert asked == ["tier = gold"]


def test_cli_survey_says_which_value_of_a_category_to_name(tmp_path):
    csv = tmp_path / "customers.csv"
    pd.DataFrame({"points": np.arange(90.0), "tier": np.tile(["basic", "silver", "gold"], 30)}
                 ).to_csv(csv, index=False)
    refused = runner.invoke(app, ["survey", str(csv), "--treatment", "tier", "--out",
                                  str(tmp_path / "out")])
    assert refused.exit_code == 2 and "Traceback" not in refused.output
    assert "the treatment tier has 3 values" in refused.output and "tier = " in refused.output


def test_cli_survey_repeated_cutoffs_on_one_column_all_run(tmp_path):
    """Issue #48: two --cutoff flags on one column must both be evaluated."""
    csv = _write_synthetic_csv(tmp_path)
    out = tmp_path / "out"
    result = runner.invoke(
        app,
        ["survey", str(csv), "--seed", "0", *_FAST, "--out", str(out),
         "--cutoff", "x0=0.4", "--cutoff", "x0=0.6", "--cutoff", "x1=0.5",
         "--threshold", "x0=0.4", "--threshold", "x0=0.6"],
    )
    assert result.exit_code == 0, result.output
    saved = json.loads((out / "survey.json").read_text())
    fams = saved["families"]

    per_cutoff = fams["kink"]["diagnostics"]["per_cutoff"]
    assert set(per_cutoff) == {"x0=0.4", "x0=0.6", "x1"}
    assert per_cutoff["x0=0.4"]["cutoff"] == 0.4
    assert per_cutoff["x0=0.6"]["cutoff"] == 0.6
    assert per_cutoff["x1"]["cutoff"] == 0.5
    assert fams["kink"]["diagnostics"]["cutoffs"] == {
        "x0=0.4": 0.4, "x0=0.6": 0.6, "x1": 0.5,
    }

    per_threshold = fams["bunching"]["diagnostics"]["per_threshold"]
    assert set(per_threshold) == {"x0=0.4", "x0=0.6"}
    assert per_threshold["x0=0.4"]["threshold"] == 0.4
    assert per_threshold["x0=0.6"]["threshold"] == 0.6


def test_cli_survey_exact_duplicate_cutoff_flags_deduplicate(tmp_path):
    csv = _write_synthetic_csv(tmp_path)
    out = tmp_path / "out"
    result = runner.invoke(
        app,
        ["survey", str(csv), "--seed", "0", *_FAST, "--out", str(out),
         "--cutoff", "x0=0.5", "--cutoff", "x0=0.5"],
    )
    assert result.exit_code == 0, result.output
    saved = json.loads((out / "survey.json").read_text())
    assert saved["families"]["kink"]["diagnostics"]["cutoffs"] == {"x0": 0.5}
