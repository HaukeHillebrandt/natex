"""Which files of a folder are tables of the user, and what a plan may say."""

import gzip
import json

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from natex.cli import app
from natex.data.files import read_table
from natex.sweep.tables import find_tables, left_out


def _sales(n=40, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"year": np.arange(1980, 1980 + n),
                         "sales": rng.normal(100, 5, n).round(1)})


def _run(*args):
    return CliRunner().invoke(app, ["sweep", *map(str, args), "--workers", "1", "--replicas", "19"])


# ---------------------------------------------------------------------------------------
# a folder
# ---------------------------------------------------------------------------------------


def test_a_second_run_does_not_search_what_the_first_one_wrote(tmp_path, monkeypatch):
    _sales().to_csv(tmp_path / "sales.csv", index=False)
    monkeypatch.chdir(tmp_path)
    for _ in range(2):
        r = _run(".")
        assert r.exit_code == 0, r.output
        assert r.output.count(" questions, ") == 1 and "sales.csv: 40 rows" in r.output
    assert "left out: out/sweep (natex writes there)\n" in r.output.replace("\\", "/")
    assert [t.name for t in find_tables(["."])] == ["sales.csv"]  # nobody says where it went


def test_an_older_report_elsewhere_in_the_folder_is_known_by_its_files(tmp_path):
    _sales().to_csv(tmp_path / "sales.csv", index=False)
    old = tmp_path / "march" / "sales"
    old.mkdir(parents=True)
    (old / "findings.json").write_text("{}")
    _sales().to_csv(old / "tests.csv", index=False)
    mine = tmp_path / "own"
    mine.mkdir()
    _sales().to_csv(mine / "tests.csv", index=False)  # a table of the user that has this name
    assert [t.path.parent.name for t in find_tables([tmp_path])] == ["own", tmp_path.name]
    assert left_out([tmp_path]) == [f"{old.relative_to(tmp_path)} (written by natex)"]


def test_the_folder_with_the_data_may_be_the_output_folder(tmp_path):
    _sales().to_csv(tmp_path / "sales.csv", index=False)
    for out in (tmp_path, tmp_path.parent):
        assert [t.name for t in find_tables([tmp_path], out)] == ["sales.csv"]


@pytest.mark.parametrize("name, write", [
    ("B.CSV", lambda d, p: d.to_csv(p, index=False)),
    ("b.Tsv", lambda d, p: d.to_csv(p, index=False, sep="\t")),
    ("b.txt", lambda d, p: d.to_csv(p, index=False, sep="\t")),
    ("B.TXT", lambda d, p: d.to_csv(p, index=False, sep=";")),
    ("b.tab", lambda d, p: d.to_csv(p, index=False, sep="\t")),
    ("b.txt", lambda d, p: d.to_csv(p, index=False, sep="\t", encoding="utf-16")),
    ("B.CSV.GZ", lambda d, p: p.write_bytes(gzip.compress(d.to_csv(index=False).encode()))),
    ("B.DTA", lambda d, p: d.to_stata(p.with_suffix(".dta"), write_index=False) or p.with_suffix(
        ".dta").rename(p)),
    ("B.XLSX", lambda d, p: pytest.importorskip("openpyxl") and (d.to_excel(
        p.with_suffix(".xlsx"), index=False) or p.with_suffix(".xlsx").rename(p)))])
def test_every_table_is_found_and_read_however_its_name_is_written(tmp_path, name, write):
    write(_sales(), tmp_path / name)
    (t,) = find_tables([tmp_path])
    assert t.name == name and left_out([tmp_path]) == []
    pd.testing.assert_frame_equal(read_table(t.path), _sales(), check_dtype=False)


def test_notes_are_no_tables_and_what_may_be_one_is_named(tmp_path):
    (tmp_path / "readme.txt").write_text("not a table")
    (tmp_path / "licence.txt").write_text("\n".join((
        "You may use, copy and change this", "as long as you say so, in every copy, to everybody",
        "No promise is made", "about the numbers, the names, the dates, or anything", "", "Me")))
    (tmp_path / "picture.png").write_bytes(b"\x89PNG")
    (tmp_path / "old.XLS").write_bytes(b"\xd0\xcf")
    (tmp_path / "survey.sav").write_bytes(b"$FL2")
    (tmp_path / "from_r.txt").write_text('"year" "sales"\n' + "\n".join(
        f'"{i}" {2000 + i} {i * 7 % 5}' for i in range(20)))
    _sales().to_csv(tmp_path / "sales.csv", index=False)
    assert [t.name for t in find_tables([tmp_path])] == ["sales.csv"]
    assert left_out([tmp_path]) == [
        "from_r.txt (spaces between the cells)", "old.XLS", "survey.sav"]
    r = _run(tmp_path, "--out", tmp_path.parent / "elsewhere")
    (line,) = [q for q in r.output.splitlines() if q.startswith("left out: ")]
    assert all(k in line for k in ("from_r.txt", "old.XLS", "survey.sav"))
    assert "readme" not in r.output


def test_a_note_that_cannot_be_opened_stops_nothing(tmp_path, monkeypatch):
    _sales().to_csv(tmp_path / "sales.csv", index=False)
    (tmp_path / "locked.txt").write_text("a\tb\n" * 9)

    def locked(path):
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr("natex.data.files._head", locked)
    assert [t.name for t in find_tables([tmp_path])] == ["sales.csv"]


def test_a_folder_without_tables_says_what_it_has(tmp_path):
    (tmp_path / "old.xls").write_bytes(b"\xd0\xcf")
    r = _run(tmp_path)
    assert r.exit_code == 2 and "left out: old.xls" in r.output and "no tables found" in r.output


# ---------------------------------------------------------------------------------------
# a plan
# ---------------------------------------------------------------------------------------


def _plan(folder, **entry):
    _sales().to_csv(folder / "sales.csv", index=False)
    path = folder / "plan.json"
    path.write_text(json.dumps([{"file": "sales.csv", **entry}]))
    return path


def test_a_single_word_or_cutoff_in_a_plan_is_a_list_of_one(tmp_path):
    (t,) = find_tables([_plan(tmp_path, at=["year", 2000, "a law"], ignore="employee_id",
                              targets="sales", groups="town = Ash", assigned="arm within town",
                              designs="its", running="year", about="Sales.", units=None)])
    assert t.options == {
        "at": [("year", 2000, "a law")], "ignore": ["employee_id"], "targets": ["sales"],
        "groups": ["town = Ash"], "assigned": ["arm within town"], "designs": ["its"],
        "running": ["year"], "about": "Sales."}
    for at in (["year", 2000], [["year", 2000]], [["year", 2000, None]]):
        assert find_tables([_plan(tmp_path, at=at)])[0].options["at"] == [("year", 2000, None)]
    assert find_tables([_plan(tmp_path, at=["year", 2000, 7])])[0].options["at"][0][2] == "7"
    spell = ["date", ["2020-03-16", "2020-05-31"], "lockdown"]
    for at in (spell, [spell]):
        assert find_tables([_plan(tmp_path, at=at)])[0].options["at"] == [tuple(spell)]
    assert find_tables([_plan(tmp_path, ignore=[2001, "x"])])[0].options["ignore"] == ["2001", "x"]
    assert find_tables([_plan(tmp_path, designs=[], at=[], targets=[])])[0].options == {}


@pytest.mark.parametrize("entry, said", [
    ({"at": 2000}, '"at" has to be a list of cutoffs'), ({"at": [["year"]]}, '"at" has to be'),
    ({"at": [[1, 2000]]}, '"at" has to be'), ({"at": [["year", None]]}, '"at" has to be'),
    ({"at": "year=2000"}, '"at" has to be'), ({"at": [["year", 2000, ["a"]]]}, '"at" has to be'),
    ({"ignore": {"a": 1}}, '"ignore" has to be a list of names'),
    ({"targets": [["sales"]]}, '"targets" has to be a list of names'),
    ({"about": ["Sales."]}, '"about" has to be a text'), ({"rows": 3}, '"rows" has to be a text'),
    ({"file": 3}, '"file" has to be a text'), ({"name": ["a"]}, '"name" has to be a text')])
def test_a_plan_says_which_of_its_entries_is_wrong(tmp_path, entry, said):
    r = _run(_plan(tmp_path, **entry), "--out", tmp_path / "out")
    assert r.exit_code == 2 and isinstance(r.exception, SystemExit), r.output
    assert said in r.output and "plan.json" in r.output and not (tmp_path / "out").exists()


def test_a_plan_that_is_no_json_is_said_to_be_none(tmp_path):
    (tmp_path / "plan.json").write_text('[{"file": "a.csv" "name": "A"}]')
    r = _run(tmp_path / "plan.json")
    assert r.exit_code == 2 and "plan.json: this is no valid JSON: " in r.output


# ---------------------------------------------------------------------------------------
# options and help
# ---------------------------------------------------------------------------------------


def test_an_unknown_design_is_reported_beside_a_known_one(tmp_path):
    _sales().to_csv(tmp_path / "sales.csv", index=False)
    r = _run(tmp_path / "sales.csv", "--design", "its", "--design", "foo", "--out", tmp_path / "o")
    assert r.exit_code == 0
    assert "no answer: natex has no design 'foo', only rd, " in " ".join(r.output.split())


@pytest.mark.parametrize("command", ["study", "survey", "discover"])
def test_the_help_names_the_extra_that_has_to_be_installed(command):
    r = CliRunner().invoke(app, [command, "--help"], env={"COLUMNS": "200"})
    assert "natex-discovery[llm]" in r.output and "\\[" not in r.output
