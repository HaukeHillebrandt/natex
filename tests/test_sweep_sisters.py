"""What one table shows is asked again in the others that have the same columns."""

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from natex import cli
from natex.sweep.runner import sweep
from natex.sweep.sisters import ask_again, shared


def _births(seed, effect=400, n=50, start=1970):
    g = np.random.default_rng(seed)
    year = np.arange(start, start + n)
    return pd.DataFrame({"year": year, "births": np.round(900 + effect * (year >= 1995) + g.normal(
        0, 40, n)), "rain": g.normal(80, 9, n).round(1)})


def _asked(tables, **kw):
    """{table: (grade, what the other tables say)} of its jump, and what nobody asked is missing."""
    kw = {"designs": ["its"], "replicas": 99, **kw}
    results = [sweep(d, rng=np.random.default_rng(0), name=k, **kw) for k, d in tables.items()]
    return {r.name: (f.grade, c.passed, c.detail) for r, f, c in ask_again(
        results, np.random.default_rng(0), replicas=99)}, results


def test_the_same_in_another_table_is_told_and_keeps_the_grade():
    said, results = _asked({"north": _births(0), "south": _births(1), "west": _births(2)})
    assert said["north"] == ("moderate", True, "the same in 2 of 2 other tables")
    said, _ = _asked({"north": _births(0), "south": _births(1)})
    assert said["north"] == ("moderate", True, "the same in south")


@pytest.mark.parametrize("effect, told", [(0, "not there in south (50 rows, 95% interval "),
                                          (-400, "the other way round in south (50 rows, ")])
def test_what_a_table_as_large_does_not_show_is_weak(effect, told):
    said, results = _asked({"north": _births(0), "south": _births(3, effect)})
    assert said["north"][:2] == ("weak", False) and said["north"][2].startswith(told)
    assert results[0].findings[0].grade == "weak" and results[0].count.startswith("0 findings")
    assert results[0].findings[0].checks[-1].name == "other tables"


def test_most_of_the_tables_decide():
    some = {"north": _births(0), "south": _births(1), "west": _births(2), "east": _births(3, 0)}
    grade, passed, told = _asked(some)[0]["north"]
    assert (grade, passed) == ("moderate", True)
    assert told.startswith("the same in 2 of 3 other tables; not there in east (50 rows, ")


def test_a_copy_confirms_nothing_but_can_refute():
    """The newest rows of a longer copy say that the rise has ended, or nothing new at all."""
    old, later = _births(0), _births(5, 400, 8, 2020)
    assert _asked({"old": old, "copy": old.sample(frac=1, random_state=1)})[0] == {}
    assert _asked({"old": old, "longer": pd.concat([old, later])})[0] == {}
    said, _ = _asked({"old": old, "copy": old, "south": _births(1), "south again": _births(1)})
    assert said["old"][2] == "the same in south"
    revised = old.assign(births=_births(6, 0)["births"])
    assert _asked({"old": old, "revised": revised})[0]["old"][:2] == ("weak", False)


def test_a_small_or_another_table_says_nothing_against_it():
    small = _births(4, 0, 14, 1988)
    said, _ = _asked({"north": _births(0), "small": small})
    assert said == {} or said["north"][:2] == ("moderate", None)
    other = _births(3, 0).rename(columns={"births": "deaths"})
    assert _asked({"north": _births(0), "other": other})[0] == {}


def _towns(seed, towns, effect):
    """Rents in ten towns; they rise in Ash from 2003 on."""
    g = np.random.default_rng(seed)
    rows = [
        (t, y, 500 + 10 * k + 3 * (y - 1990) + effect * (t == "Ash" and y >= 2003) + g.normal(0, 4))
        for k, t in enumerate(towns)
        for y in range(1990, 2015)
    ]
    return pd.DataFrame(rows, columns=["town", "year", "rent"]).round(1)


def test_a_group_is_asked_about_where_it_exists():
    names = ["Ash", "Birch", "Cedar", "Dogwood", "Elm", "Fir", "Gum", "Hazel"]
    kw = {"designs": ["did"], "groups": ["town = Ash"]}
    said, _ = _asked({"one": _towns(0, names, 60), "two": _towns(1, names, 60)}, **kw)
    assert said["one"][1:] == (True, "the same in two")
    results = [
        sweep(_towns(0, names, 60), rng=np.random.default_rng(0), replicas=99, name="one", **kw),
        sweep(
            _towns(1, [n + "ville" for n in names], 0),
            rng=np.random.default_rng(0),
            replicas=99,
            name="two",
            designs=["did"],
        ),
    ]
    assert list(ask_again(results, np.random.default_rng(0), replicas=99)) == []


def test_logarithms_in_one_table_and_none_in_the_other():
    """A limit at 20,000 is the same place on both scales."""
    def people(seed, spread):
        g = np.random.default_rng(seed)
        income = np.round(20000 * np.exp(g.normal(0, spread, 900)))
        return pd.DataFrame(
            {
                "income": income,
                "visits": np.round(5 + 2 * (income >= 20000) + g.normal(0, 1, 900), 1),
            }
        )
    tables = {"wide": people(0, 1.2), "narrow": people(1, 0.15)}
    said, results = _asked(tables, designs=["rd"], targets=["visits"])
    assert {r.table["income"].transform for r in results} == {"log10", "identity"}
    assert said["wide"][1:] == (True, "the same in narrow")
    assert said["narrow"][1:] == (True, "the same in wide")


def test_shared_rows_are_counted_in_any_order():
    a = sweep(_births(0), replicas=49, designs=["its"]).table
    b = sweep(_births(0).iloc[::-1].head(30), replicas=49, designs=["its"]).table
    c = sweep(_births(1), replicas=49, designs=["its"]).table
    assert shared(a, b) == shared(b, a) == 1.0 and shared(a, c) == 0.0


def test_the_command_asks_again_and_the_page_says_so(tmp_path):
    (tmp_path / "data").mkdir()
    _births(0).to_csv(tmp_path / "data" / "north.csv", index=False)
    _births(3, 0).to_csv(tmp_path / "data" / "south.csv", index=False)
    r = CliRunner().invoke(cli.app, [
        "sweep", str(tmp_path / "data"), "--out", str(tmp_path / "out"), "--workers", "1",
        "--replicas", "99", "--design", "its"])
    assert r.exit_code == 0, r.output
    told = " ".join(r.output.split())
    assert (
        "north.csv, asked again elsewhere: A jump in births in 1995 (weak): not there in south"
        in told
    )
    page = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert "A jump in births in 1995 (north.csv). Not there in south.csv (50 rows" in page
