"""``natex sweep`` with several tables: what one of them lacks costs the others nothing."""

import json

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from natex import cli
from natex.sweep.runner import sweep


def _births(n=50, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    year = np.arange(1970, 1970 + n)
    return pd.DataFrame({"id": rng.permutation(n) * 7 + 3, "year": year,
                         "births": np.round(900 + 400 * (year >= 1995) + rng.normal(0, 40, n))})


def _deaths(n=50, seed=1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"year": np.arange(1970, 1970 + n),
                         "deaths": np.round(700 + rng.normal(0, 30, n))})


def _run(*args, out=None, replicas=99):
    args = ["sweep", *map(str, args), "--workers", "1", "--replicas", str(replicas)]
    return CliRunner().invoke(cli.app, args + ([] if out is None else ["--out", str(out)]))


@pytest.fixture
def folder(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    _births().to_csv(data / "births.csv", index=False)
    _deaths().to_csv(data / "deaths.csv", index=False)
    return data


def _page(out) -> str:
    return (out / "report.md").read_text(encoding="utf-8")


def test_a_table_without_rows_is_said_to_have_none_and_the_others_are_reported(folder, tmp_path):
    (folder / "not_yet_filled.csv").write_text("year,deaths\n")
    (folder / "remark.csv").write_text("These numbers follow in May\n")
    r = _run(folder, out=tmp_path / "out")
    assert r.exit_code == 0, r.output
    assert "A jump in births in 1995" in r.output and r.output.count("the table has no rows") == 2
    assert "--at" not in r.output  # which nobody used
    assert "A jump in births in 1995" in _page(tmp_path / "out")
    assert (tmp_path / "out" / "births" / "findings.json").is_file()


def test_a_table_without_rows_is_no_error_for_who_calls_from_python():
    out = sweep(pd.DataFrame({"year": [], "deaths": []}), rows="villages")
    assert out.findings == [] and out.asked == 0
    assert out.remarks == ["nothing to test: the table has no villages"]


@pytest.mark.parametrize("args, said", [
    (["--ignore", "id"], "--ignore id"), (["--at", "births=1200=a target"], "--at births")])
def test_what_only_some_tables_have_is_used_in_these(folder, tmp_path, args, said):
    r = _run(folder, *args, out=tmp_path / "out")
    assert r.exit_code == 0, r.output
    (line,) = [q for q in r.output.splitlines() if "has no such column" in q]
    assert said in line and r.output.index("deaths.csv") < r.output.index(line)
    assert line.strip() in _page(tmp_path / "out")
    for name in ("births", "deaths"):
        assert (tmp_path / "out" / name / "tests.csv").is_file()


@pytest.mark.parametrize("args", [["--outcome", "births"], ["--group", "births < 1000"]])
def test_a_table_that_lacks_what_is_asked_about_is_left_out(folder, tmp_path, args):
    r = _run(folder, *args, out=tmp_path / "out")
    assert r.exit_code == 0, r.output
    assert "deaths.csv: left out, it has no column births" in r.output
    assert "deaths.csv could not be used: it has no column births." in _page(tmp_path / "out")
    assert sorted(p.name for p in (tmp_path / "out").iterdir() if p.is_dir()) == ["births"]


def test_each_of_two_outcomes_is_asked_about_where_it_is(folder, tmp_path):
    r = _run(folder, "--outcome", "births", "--outcome", "deaths", out=tmp_path / "out")
    assert r.exit_code == 0 and "left out" not in r.output, r.output
    for name in ("births", "deaths"):
        assert set(pd.read_csv(tmp_path / "out" / name / "tests.csv").target) == {name}


@pytest.mark.parametrize("args, option", [
    (["--ignore", "idd"], "--ignore"), (["--outcome", "brths"], "--outcome"),
    (["--at", "yaer=1995"], "--at"), (["--group", "twon = Ash"], "--group"),
    (["--assigned", "arm"], "--assigned")])
def test_a_name_that_no_table_has_is_an_error_of_its_own_option(folder, tmp_path, args, option):
    for tables in ([folder], [folder / "births.csv"]):
        r = _run(*tables, *args, out=tmp_path / "out")
        assert r.exit_code == 2 and isinstance(r.exception, SystemExit), r.output
        assert f"births.csv: {option}: " in r.output
        assert not (tmp_path / "out").exists()


def test_a_fault_in_one_table_does_not_cost_the_others_their_answers(folder, tmp_path, monkeypatch):
    def broken(df, **kw):
        if "deaths" in df:
            raise IndexError("list index out of range")
        return sweep(df, **kw)

    monkeypatch.setattr(cli, "run_sweep", broken)
    r = _run(folder, out=tmp_path / "out")
    assert r.exit_code == 0, r.output
    assert "deaths.csv: natex stopped with IndexError: list index out of range" in r.output
    assert "deaths.csv could not be used: natex stopped with IndexError" in _page(tmp_path / "out")
    r = _run(folder / "deaths.csv", out=tmp_path / "out")
    assert isinstance(r.exception, IndexError)  # one table: whoever reports it needs the trace


def test_an_error_in_a_plan_names_the_entry_of_the_plan(folder, tmp_path):
    plan = folder / "plan.json"
    plan.write_text(json.dumps([{"file": "births.csv", "targets": ["brths"]},
                                {"file": "deaths.csv", "targets": ["deaths"]}]))
    r = _run(plan, out=tmp_path / "out")
    assert r.exit_code == 0, r.output
    assert 'births.csv: "targets" in the plan: no usable column named \'brths\'' in r.output
    assert "deaths.csv: 50 rows" in r.output


def test_an_error_says_which_argument_it_is_about():
    from natex.sweep.runner import WrongName

    df = _births()
    for kw, argument in (({"ignore": ["idd"]}, "ignore"), ({"targets": ["brths"]}, "targets"),
                         ({"at": [("yaer", 1995, None)]}, "at"), ({"groups": ["twon"]}, "groups"),
                         ({"groups": ["births"]}, "groups"), ({"units": "state"}, "units"),
                         ({"assigned": ["arm"]}, "assigned"), ({"running": ["when"]}, "running")):
        with pytest.raises(WrongName) as e:
            sweep(df.drop(columns="year") if "units" in kw else df, replicas=19, **kw)
        assert e.value.argument == argument
