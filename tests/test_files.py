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
from natex.survey.runner import survey
from natex.sweep.runner import sweep
from natex.sweep.tables import find_tables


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
    assert (
        study(path, rng=np.random.default_rng(0)).profile
        == study(df, rng=np.random.default_rng(0)).profile
    )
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
    assert list(df.columns) == ["town", "wage", "year"] and list(df["town"]) == [
        "Ulm",
        "Bonn",
        "Jena",
    ]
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


@pytest.mark.parametrize("above", [
    "", "Category: All categories\n\n", "Deaths in Bavaria\n", "Deaths in Bavaria,\n,\n",
    "Deaths in Bavaria, 1950 to 2020\n", "Deaths in Bavaria, 1950 to 2020\nSource: office\n\n",
    "Deaths in Bavaria\n\nSource: office\n\n", '"Deaths, 1950 to 2020"\n"Source: office, 2021"\n'])
@pytest.mark.parametrize("names, rows", [
    ("Week,home office: (Worldwide)", [f"2018-{m:02d}-07,{40 + m}" for m in range(1, 13)]),
    ("Region,flu: (2019)", [f"Land {c},{ord(c)}" for c in "ABCDEFGHIJKL"]),
    ("year,deaths", ["1950,", "1951,n.a.", *(f"{y},{y - 950}" for y in range(1952, 1970))]),
    ("state,since", ["Ohio,never", "Utah,never", *(f"{c}-land,{1900 + ord(c)}" for c in "ABCDEF")]),
    ("year,deaths,births", [f"{y},{y - 950},{y - 900}" for y in range(1950, 1970)])])
def test_a_title_above_two_columns_is_no_header(above, names, rows, tmp_path):
    """Google Trends writes "Category: All categories", an empty line, and then the weeks. They were
    read as one column with the name "Category: All categories", and the weeks were gone."""
    (tmp_path / "t.csv").write_text(above + "\n".join([names, *rows]) + "\n")
    df = read_table(tmp_path / "t.csv")
    assert list(df.columns) == names.split(",") and len(df) == len(rows)
    (tmp_path / "t.csv").write_text(above + "\n".join([names, "", *rows]) + "\n")
    assert len(read_table(tmp_path / "t.csv")) == len(rows) or names == "state,since"


def test_names_that_are_numbers_or_missing_are_still_the_header(tmp_path):
    for text, names in (("People\n\nCountry,2001\nChad,8\nMali,11\nTogo,5\n", ["Country", "2001"]),
                        ("People\nland,2001 people\nChad,8\nMali,11\n", ["land", "2001 people"]),
                        ("People\nland,people\nChad,8 million\nMali,11 million\n",
                         ["land", "people"]),
                        (",x\n0,1.5\n1,2.5\n", ["Unnamed: 0", "x"]),
                        ("name,colour\na,red\nb,blue\n\nSource: office\n", ["name", "colour"]),
                        ("Colours\n\nname,colour\na,red\nb,blue\n", ["name", "colour"]),
                        ("2020,\n,\nMonth,price\nJan 2020,5\nFeb 2020,6\n", ["Month", "price"]),
                        ("state,since\n\nOhio,never\nUtah,never\nIowa,1990\nMaine,1994\n",
                         ["state", "since"]),
                        ("year,deaths\n,persons\n1950,10\n1951,11\n", ["year", "deaths"])):
        (tmp_path / "t.csv").write_text(text)
        assert list(read_table(tmp_path / "t.csv").columns) == names, text


def test_one_more_separator_at_the_end_of_each_line_moves_no_name(tmp_path):
    """The dates became the names of the rows, "date" held the prices, and "price" the rooms."""
    rows = ["2018-01-07,50.1,3", "2018-01-14,51.2,4", "2018-01-21,49.9,2"]
    path = tmp_path / "t.csv"
    for more in ("", ",", ",,"):
        path.write_text("date,price,rooms\n" + "".join(f"{r}{more}\n" for r in rows))
        df = read_table(path)
        assert list(df.columns) == ["date", "price", "rooms"] and list(df["rooms"]) == [3, 4, 2]
        assert list(df["date"]) == ["2018-01-07", "2018-01-14", "2018-01-21"]
    path.write_text("price,rooms\n" + "".join(f"{r}\n" for r in rows))  # R: dates name the rows
    frame, read_as = typed_frame(read_table(path))
    assert list(frame["price"]) == [50.1, 51.2, 49.9] and list(frame["rooms"]) == [3, 4, 2]
    assert read_as == {"Unnamed: 0": "date"}
    path.write_text("deaths,births\n1950,10,20\n1951,11,21\n1952,12,19\n")
    assert list(read_table(path)["Unnamed: 0"]) == [1950, 1951, 1952]


def test_blanks_separate_the_cells_if_nothing_else_does(tmp_path):
    """R's write.table does so, and then there was one column and nothing to test."""
    path = tmp_path / "t.txt"
    for text, names in (('"mpg" "cyl"\n"Mazda RX4" 21 6\n"Fiat" 32.4 4\n', "Unnamed: 0,mpg,cyl"),
                        ('"mpg" "town"\n21 "New York"\n32.4 "Ohio"\n', "mpg,town"),
                        ("  year   deaths\n  1950   1000 \n  1951     NA\n", "year,deaths"),
                        ('"mpg" "hp"\n21 160\n32 110\n', "mpg,hp"),
                        ("town people\nOslo 5\nBern 7\n", "town,people"),
                        ("day price\n2018-01-07 50.1\n2018-01-14 51.2\n", "day,price")):
        path.write_text(text)
        df = read_table(path)
        assert list(df.columns) == names.split(",") and len(df) == 2, text
        assert "notes" not in df.attrs
    for text in ("created at\n2020-01-01 10:00:00\n2020-01-02 11:00:00\n",
                 "month\nMay 2020\nJune 2020\n", "first name\nJohn Smith\nMary Jones\n",
                 "the value\n1 234\n12 345\n", "way home\n5 km\n7 km\n",
                 "income\n100\n200\n", "year deaths births\n1950 100 200\n1951     210\n"):
        path.write_text(text)
        df = read_table(path)
        name = text.split("\n")[0]
        assert list(df.columns) == [name] and len(df) == 2, text
        assert df.attrs["notes"][0].startswith(f"read as one column: {name}. If there are more")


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


def _sales(path, more="", sep=";"):
    """Sales as a German office writes them, with one more cell in each row."""
    sales = [969, 1231, 1150, 898, 1300, 45000, 7] * 8
    days = pd.date_range("2019-06-01", periods=len(sales))
    lines = [sep.join([f"{d:%d.%m.%Y}", f"{x:,}".replace(",", "."), *([more] if more else [])])
             for d, x in zip(days, sales, strict=True)]
    names = ["day", "sales", "more", "hour"][:lines[0].count(sep) + 1]
    path.write_text("\n".join([sep.join(names), *lines]))
    return read_table(path), sales


@pytest.mark.parametrize("sep, more", [(";", "9,6"), (";", "1.231,50"), (";", "1.231.000"),
                                       (";", "0,075"), (";", "9,6 \u20ac"), (",", '"9,6"')])
def test_a_point_between_thousands_is_no_decimal_point(sep, more, tmp_path):
    """A rise from 969 to 1.231 was a fall by more than 99%, although another column with 9,6 tells
    what a point means in this file."""
    df, sales = _sales(tmp_path / "t.csv", more, sep)
    assert list(df["sales"]) == sales and "notes" not in df.attrs
    euros = df.assign(sales=[f"{x:,} \u20ac".replace(",", ".") for x in sales])
    assert list(typed_frame(euros)[0]["sales"]) == sales


def test_a_file_that_does_not_tell_what_a_point_means_gets_a_note(tmp_path):
    df, sales = _sales(tmp_path / "t.csv")
    assert list(df["sales"])[:2] == [969, 1.231]
    found = sweep(df, at=[("day", "20.06.2019", None)], search=False, replicas=19)
    told = "read as a number with decimals: 1.231 in sales. The file does not tell whether a point"
    assert found.remarks[0].startswith(told)
    df, _ = _sales(tmp_path / "t.csv", "9,6;12.30")  # a decimal comma, and an hour with a point
    assert list(df["sales"])[:2] == [969, 1.231] and df.attrs["notes"][0].startswith(told)
    df, _ = _sales(tmp_path / "t.csv", "9.6")  # a decimal point
    assert list(df["sales"])[:2] == [969, 1.231] and "notes" not in df.attrs
    for cells in ("1.231,2.5,3.125", "0.969,1.231,1.15", "969,1231,1.231", "1.231,2.105,3.125",
                  "969,898,1231"):
        rows = [f"{c};Ulm\n" for c in cells.split(",")]
        (tmp_path / "t.csv").write_text("".join(["x;town\n", *rows]))
        df = read_table(tmp_path / "t.csv")
        assert list(df["x"]) == [float(c) for c in cells.split(",")] and "notes" not in df.attrs


def test_infinite_values_are_read_without_a_warning(tmp_path, recwarn):
    path = tmp_path / "t.csv"
    path.write_text("a,b\n1.5,2\ninf,3\n-inf,4\n")
    assert read_table(path)["a"].tolist() == [1.5, np.inf, -np.inf]
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]


def test_the_survey_reads_a_file_as_all_other_commands_do(tmp_path):
    """It took a file with semicolons for a table with one column, "date;price"."""
    (tmp_path / "t.csv").write_text("date;price\n" + "".join(f"2018-01-{d:02d};{d},5\n"
                                                           for d in range(1, 29)))
    with pytest.raises(ValueError, match=r"not in the table: \['size'\]"):
        survey(tmp_path / "t.csv", rng=np.random.default_rng(0), out_dir=tmp_path, time="date",
               outcomes=["price", "size"])


class _Book:
    """An Excel file for a machine without openpyxl: its cells, read as pandas reads them."""

    def __init__(self, sheets):
        self.sheets, self.sheet_names = sheets, list(sheets)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None

    def parse(self, name, header=0, skiprows=0, nrows=None):
        cells = pd.DataFrame(self.sheets[name]).iloc[skiprows:][:nrows].reset_index(drop=True)
        if header is None:
            return cells
        names = [f"Unnamed: {i}" if pd.isna(c) else c for i, c in enumerate(cells.iloc[0])]
        return cells.iloc[1:].reset_index(drop=True).set_axis(names, axis=1).infer_objects()


_FLATS = [["sold", "price\nper m2", "rooms"], *(
    [pd.Timestamp("2016-01-03") + pd.Timedelta(days=9 * i), 2000.5 + i, i % 5 + 1]
    for i in range(40))]
_TITLE = [["Table 1: Flats sold in Cologne"], ["Source: land registry"], [None]]


@pytest.mark.parametrize("sheets, others", [
    ({"T1": _FLATS}, ""), ({"T1": _TITLE + _FLATS}, ""),
    ({"T1": [[None], *_FLATS[:1], [None], *_FLATS[1:]]}, ""),
    ({"Read me": [["Flats sold"], ["Source: land registry"]], "T1": _FLATS}, ""),
    ({"About": [["Version", 1.2], ["Contact", "land registry"], ["Phone", "none"]], "Empty": [],
      "T1": _TITLE + _FLATS}, ""),
    ({"T1": _TITLE + _FLATS, "2017": _FLATS},
     ". One more sheet holds a table and was not read: 2017."),
    ({"T1": _FLATS, "2017": _FLATS, "Notes": [["a"]], "2018": _TITLE + _FLATS},
     ". 2 more sheets hold tables and were not read: 2017, 2018."),
])
def test_the_table_of_an_excel_file_is_found_below_titles(sheets, others, monkeypatch):
    """Two title lines gave columns called "Unnamed: 1", a first sheet with remarks gave nothing to
    test, and of two sheets one was read without a word."""
    monkeypatch.setattr(pd, "ExcelFile", lambda path: _Book(sheets))
    df = read_table("flats.XLSX")
    assert list(df.columns) == ["sold", "price per m2", "rooms"] and len(df) == 40
    assert df["sold"].iloc[0] == pd.Timestamp("2016-01-03") and df["rooms"].sum() == 120
    notes = df.attrs.get("notes", [])
    assert notes[0].startswith(f"read as one table: the sheet T1{others}") if others else not notes


def test_two_columns_below_a_title_in_an_excel_file(monkeypatch):
    for names in (["Country", 2001], ["Country", "people"]):
        rows = [["Population", None], [None, None], names, ["Chad", 8], ["Mali", 11], ["Togo", 5]]
        monkeypatch.setattr(pd, "ExcelFile", lambda path, rows=rows: _Book({"T1": rows}))
        assert list(read_table("t.xlsx").columns) == names
    words = [["name", "colour"], ["a", "red"], ["b", "blue"]]
    monkeypatch.setattr(pd, "ExcelFile", lambda path: _Book({"T1": words}))
    assert list(read_table("t.xlsx").columns) == ["name", "colour"]


def test_a_real_excel_file_with_a_title_and_a_sheet_of_remarks(tmp_path):
    pytest.importorskip("openpyxl")
    df = pd.DataFrame(_FLATS[1:], columns=["sold", "price", "rooms"])
    with pd.ExcelWriter(tmp_path / "flats.xlsx") as file:
        pd.DataFrame({"Read me": ["Flats sold"]}).to_excel(file, sheet_name="About", index=False)
        df.to_excel(file, sheet_name="T1", index=False, startrow=3)
        file.sheets["T1"]["A1"] = "Table 1: Flats sold in Cologne"
    found = read_table((tmp_path / "flats.xlsx").rename(tmp_path / "FLATS.XLSX"))
    pd.testing.assert_frame_equal(found, df, check_dtype=False)


def test_a_real_parquet_file(tmp_path):
    pytest.importorskip("pyarrow")
    df = pd.DataFrame(_FLATS[1:], columns=["sold", "price", "rooms"])
    df.to_parquet(tmp_path / "flats.parquet")
    pd.testing.assert_frame_equal(read_table(tmp_path / "flats.parquet"), df, check_dtype=False)


def test_a_missing_package_is_named_with_the_extra_that_has_it(monkeypatch):
    def missing(*_):
        raise ImportError("Missing optional dependency 'openpyxl'")

    monkeypatch.setattr(pd, "ExcelFile", missing)
    monkeypatch.setattr(pd, "read_parquet", missing)
    for name, package in (("t.xlsx", "openpyxl"), ("t.parquet", "pyarrow")):
        with pytest.raises(ImportError, match=rf"package {package}, .* natex-discovery\[files\]"):
            read_table(name)


def test_the_ending_of_a_file_can_be_in_capitals(tmp_path):
    for name in ("A.CSV", "b.csv", "C.CSV.GZ"):
        _grants(20).to_csv(tmp_path / name.lower(), index=False)
        (tmp_path / name.lower()).rename(tmp_path / name)
        assert len(read_table(tmp_path / name)) == 20
    assert [t.name for t in find_tables([tmp_path])] == ["A.CSV", "C.CSV.GZ", "b.csv"]


def test_stata_files_keep_the_words_behind_their_numbers(tmp_path):
    df = (
        _grants()
        .rename(columns={"förderung": "arm"})
        .assign(town=pd.Categorical(_grants()["town"]))
    )
    df.to_stata(tmp_path / "t.dta", write_index=False, version=118)
    pd.testing.assert_frame_equal(
        typed_frame(read_table(tmp_path / "t.dta"))[0],
        typed_frame(df)[0],
        check_dtype=False,
        check_categorical=False,
    )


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
