"""The same table, whichever program wrote the file."""

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from natex.cli import app
from natex.data.files import read_table
from natex.data.parse import typed_frame
from natex.data.spec import Dataset
from natex.intake.analyst import study


def _grants(n=200):
    rng = np.random.default_rng(3)
    points = rng.uniform(0, 100, n).round(1)
    grant = points >= 60
    return pd.DataFrame({
        "points": points, "förderung": np.where(grant, "ja", "nein"),
        "wage": (2000 + 400 * grant + 3 * points + rng.normal(0, 200, n)).round(2),
        "town": rng.choice(["Köln; Süd", "Ulm, West", "Bonn"], n)})


@pytest.mark.parametrize("name, how", [
    ("comma.csv", {}), ("semicolon.csv", {"sep": ";"}), ("tab.txt", {"sep": "\t"}),
    ("pipe.txt", {"sep": "|"}), ("german.csv", {"sep": ";", "decimal": ",", "encoding": "cp1252"}),
    ("excel.txt", {"sep": "\t", "encoding": "utf-16"}), ("zipped.csv.gz", {"sep": ";"}),
    ("zipped.csv.zip", {"sep": ";"}), ("titles.csv", {})])
def test_every_ordinary_export_is_the_same_table(name, how, tmp_path):
    """The survey took a file with semicolons for a table with a single column, and answered
    seven times that nothing fits it. natex sweep could read the same file."""
    df, path = _grants(), tmp_path / name
    df.to_csv(path, index=False, **how)
    if name == "titles.csv":
        path.write_text("Wages in three towns\n,,,\nSource: office,2020,,\n" + path.read_text())
    pd.testing.assert_frame_equal(typed_frame(read_table(path))[0], typed_frame(df)[0])
    assert study(path, rng=np.random.default_rng(0)).profile == study(df, rng=np.random.default_rng(0)).profile
    ds = Dataset.from_csv(path, treatment="förderung", outcome="wage")
    assert ds.n == 200 and ds.spec.treatment == "förderung = ja" and ds.spec.forcing == ["points"]
    done = CliRunner().invoke(app, ["discover", str(path), "--treatment", "förderung", "--outcome",
                                    "wage", "--forcing", "points", "--out", str(tmp_path)])
    assert done.exit_code == 0 and "förderung = ja jumps at points = 60" in done.output


def test_blanks_beside_the_separator_belong_to_no_cell(tmp_path):
    """After ", " a quote was no quote: the comma in "1,200" began a new cell, all others moved
    on, and the towns became the names of the rows. No column was called wage, only " wage"."""
    path = tmp_path / "wages.csv"
    path.write_text('town, wage, year \nUlm, "1,200", 2001\nBonn, "1,300", 2002\nJena, , 2003\n')
    df = read_table(path)
    assert list(df.columns) == ["town", "wage", "year"] and list(df["town"]) == ["Ulm", "Bonn", "Jena"]
    assert list(df["wage"][:2]) == ["1,200", "1,300"] and df["wage"].isna()[2]


def test_a_name_over_two_lines_is_one_name(tmp_path):
    """It broke the headline of a finding into three lines."""
    path = tmp_path / "poll.csv"
    path.write_text('"Question","Age:\n18-34","No \n college"\n"a",1,2\n"b",3,4\n')
    assert list(read_table(path).columns) == ["Question", "Age: 18-34", "No college"]


def test_the_header_is_found_below_the_titles_of_a_statistical_office(tmp_path):
    path = tmp_path / "gdp.csv"
    path.write_text('"Data Source","World Indicators",\n\n"Last Updated Date","2024-01-02",\n\n'
                    '"Country Name","Code","2001","2002","2003",\n"Aruba","ABW","1.5","","2",\n'
                    '"Chad","TCD","","3","4",\n')
    assert list(read_table(path).columns[:5]) == ["Country Name", "Code", "2001", "2002", "2003"]
    path.write_text("Wages in Bonn, Ulm\ntown,men,women,all\nBonn,2,3,\nUlm,,1,2\nJena,2,3,\n")
    assert list(read_table(path).columns) == ["town", "men", "women", "all"]
    path.write_text(",x,y\n0,1.5,2\n1,2.5,3\n")  # the first name is missing, no title
    assert list(read_table(path)["x"]) == [1.5, 2.5]
    path.write_text('"x","y"\n"a",1.5,2\n"b",2.5,3\n')  # R gives the names of rows no header
    assert list(read_table(path)["x"]) == [1.5, 2.5]


@pytest.mark.parametrize("above, names", [
    ("a,b,c,,,,,,\n", ["a", "b", "c"]),  # nine columns, six of them empty
    (",Men,,Women,,,,,\ntown,n,share,n,share,,,,\n", ["town", "n", "share", "n.1", "share.1"])])
def test_a_note_beside_the_table_hides_no_rows(above, names, tmp_path):
    """The row with the note has more filled cells than the header. It was taken for the header,
    and the twenty rows above it were gone without a word."""
    row = ",".join("12345"[:len(names)]) + "," * (9 - len(names)) + "\n"
    note = row.replace(",,,,", ",see,note,below,")
    (tmp_path / "t.csv").write_text(above + row * 20 + note + row * 20)
    df = read_table(tmp_path / "t.csv")
    assert list(df.columns[:len(names)]) == names and len(df) == 41


def test_a_comma_in_a_name_and_in_every_number_separates_nothing(tmp_path):
    (tmp_path / "t.csv").write_text("Jahr;Umsatz, netto\n2001;5,3\n2002;6,1\n2003;7,2\n")
    df = typed_frame(read_table(tmp_path / "t.csv"))[0]
    assert list(df["Umsatz, netto"]) == [5.3, 6.1, 7.2] and list(df["Jahr"]) == [2001, 2002, 2003]


def test_stata_files_keep_the_words_behind_their_numbers(tmp_path):
    df = _grants().rename(columns={"förderung": "arm"}).assign(town=pd.Categorical(_grants()["town"]))
    df.to_stata(tmp_path / "t.dta", write_index=False, version=118)
    pd.testing.assert_frame_equal(typed_frame(read_table(tmp_path / "t.dta"))[0], typed_frame(df)[0],
                                  check_dtype=False, check_categorical=False)


def test_a_file_that_is_no_table_says_so(tmp_path):
    (tmp_path / "old.xls").write_bytes(b"\xd0\xcf\x11\xe0" + bytes(500))
    with pytest.raises(ValueError, match="old.xls is no text file.*Stata"):
        read_table(tmp_path / "old.xls")
    for command in (["survey"], ["study"], ["discover", "--treatment", "a"],
                    ["debias", "--treatment", "a", "--outcome", "b"],
                    ["instruments", "--treatment", "a"]):
        done = CliRunner().invoke(app, [command[0], str(tmp_path / "old.xls"), *command[1:],
                                        "--out", str(tmp_path)])
        assert done.exit_code == 2 and "old.xls is no text file" in done.output, command
