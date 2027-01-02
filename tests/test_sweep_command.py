"""``natex sweep`` with several tables: what one of them lacks costs the others nothing."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from natex import cli
from natex.report.page import write_page
from natex.sweep.findings import Check
from natex.sweep.report import sweep_page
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


# ---------------------------------------------------------------------------------------
# what was not asked is no "no"
# ---------------------------------------------------------------------------------------


def _countries(n=30, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"country": [f"country {i}" for i in range(n)],
                         "gdp_per_head": rng.lognormal(9, 1, n).round(),
                         "life_expectancy": rng.normal(70, 6, n).round(1)})


NO = ("from chance", "Every column was tested", "0 findings", "0 questions")  # words of a "no"


@pytest.mark.parametrize("df, why", [
    (_countries(), "only 30 complete countries (need 40)"),
    (_births(9)[["year", "births"]],
     "a sweep needs a date or a measured variable with at least 10 distinct values, and a second "
     "column; year has only 9 different dates (need 10)"),
    (pd.DataFrame({"year": np.tile(np.arange(2012, 2021), 2), "town": np.repeat(["a", "b"], 9),
                   "deaths": np.random.default_rng(0).normal(100, 5, 18)}),
     "year has only 9 different dates (need 10); only 18 countries (need 50)"),
    (_deaths().assign(deaths=7), "a sweep needs a date or a measured variable with at least 10 "
                                 "distinct values, and a second column; deaths was not used: "
                                 "constant")])
def test_a_table_without_any_answer_says_why_and_is_no_negative_result(df, why, tmp_path):
    r = sweep(df, rows="countries", name="small.csv", replicas=19)
    assert r.asked == 0 and r.remarks == [f"nothing to test: {why}"]
    page = sweep_page([r], tmp_path, figures=False)
    assert page["nothing"] == f"Nothing could be tested: {why}."
    assert page["summary"] == "Nothing could be tested"
    assert not [w for w in NO if w in json.dumps(page)]


def test_a_table_without_answers_is_not_listed_among_those_without_a_break(tmp_path):
    asked, small = sweep(_deaths(), name="deaths.csv", replicas=99), sweep(
        _countries(), name="small.csv", replicas=19)
    page = sweep_page([asked, small], tmp_path, figures=False)
    assert page["nothing"] == ("No break in these data stands out from chance. Nothing could be "
                               "tested in small.csv.")
    assert f"No break stood out from chance in deaths.csv ({asked.asked} questions)." in page["how"]
    assert "Nothing could be tested in small.csv: only 30 complete rows (need 40)." in page["how"]
    assert [a["text"] for a in page["accounts"]] == [
        f"{asked.asked} questions, 0 findings", "nothing could be tested"]


def test_the_command_says_why_nothing_could_be_tested(tmp_path):
    _countries().to_csv(tmp_path / "small.csv", index=False)
    r = _run(tmp_path / "small.csv", out=tmp_path / "out")
    assert r.exit_code == 0 and "nothing to test: only 30 complete rows (need 40)" in r.output


@pytest.mark.parametrize("kw, said", [
    ({"designs": ["its"], "targets": ["births"]}, "Only jumps and bends along time (its) in "
                                                  "births "),
    ({"targets": ["births", "deaths"]}, "Only breaks in births or deaths "),
    ({"groups": ["law"]}, "Only breaks that concern law "),
    ({"running": ["year"]}, "Only breaks along year "),
    ({"search": False, "at": [("year", 1995, None)]}, "Only the cutoffs and "
                                                      "dates "), ({}, "Every ")])
def test_the_page_says_what_a_restricted_search_looked_for(kw, said, tmp_path):
    df = _births().assign(deaths=_deaths().deaths, law=np.tile([0, 1], 25))
    r = sweep(df.drop(columns="id"), name="t", replicas=19, **kw)
    how = sweep_page([r], tmp_path, figures=False)["how"]
    assert r.asked and how[0].startswith(said)
    assert (said == "Every ") == ("Every column was tested" in " ".join(how))


def test_tables_that_were_asked_different_things_are_told_apart(tmp_path):
    a, b = (sweep(_births(), name=n, replicas=19, targets=t) for n, t in (
        ("a.csv", ["births"]), ("b.csv", None)))
    how = sweep_page([a, b], tmp_path, figures=False)["how"]
    assert how[0].startswith("a.csv: Only breaks in births ")
    assert how[1].startswith("b.csv: Every column was tested ")


# ---------------------------------------------------------------------------------------
# what did not hold up
# ---------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def doubted():
    """One finding, a break that failed a single check, and one that nothing could confirm."""
    r = sweep(_births(), name="births.csv", replicas=99)
    good, rule = r.findings[0], Check("known rule", None, "nothing says why it should happen here")
    return replace(r, findings=[good, *(replace(good, grade="weak", headline=h, checks=[rule, c])
                                        for h, c in (
        ("A jump that one check doubts", Check("other windows", False, "its interval has a zero")),
        ("A jump that nothing repeats", Check("placebo dates", None, "too few other dates"))))])


def test_every_break_that_did_not_hold_up_has_a_reason_that_is_true(doubted, tmp_path):
    page = sweep_page([doubted], tmp_path, figures=False)
    assert page["doubtful"] == [
        ["A jump that one check doubts", "Its interval has a zero"],
        ["A jump that nothing repeats", "Nothing says why it should happen here; too few other "
                                        "dates"]]
    write_page(page, tmp_path)
    for name in ("report.md", "report.html"):
        text = (tmp_path / name).read_text("utf-8")
        assert "Each of these breaks failed a check, or too few checks could confirm it." in text
        assert "more than one of the" not in text and "too large to be chance" not in text


def test_a_break_that_did_not_hold_up_is_counted_as_none_everywhere(
        doubted, folder, tmp_path, monkeypatch):
    page = sweep_page([doubted], tmp_path, figures=False)
    assert page["summary"].startswith("1 finding · 2 more did not hold up · ")
    assert page["accounts"][0]["text"] == (
        f"{doubted.asked} questions, 1 finding, 2 that did not hold up")
    monkeypatch.setattr(cli, "run_sweep", lambda df, **kw: doubted)
    r = _run(folder / "births.csv", out=tmp_path / "out")
    assert f"{doubted.asked} questions, 1 finding, 2 that did not hold up\n" in r.output
    weak = replace(doubted, findings=doubted.findings[1:])
    assert weak.count == "0 findings, 2 that did not hold up"
    assert replace(doubted, findings=doubted.findings[:1]).count == "1 finding"
