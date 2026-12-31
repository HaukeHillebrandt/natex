"""The report leads with the figure, follows with one short paragraph, and hides nothing."""

import json
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from natex.cli import app
from natex.data.files import read_table
from natex.sweep import report as report_module
from natex.sweep.findings import Check
from natex.sweep.report import describe_table, write_report
from natex.sweep.runner import sweep
from natex.sweep.tables import find_tables

ABOUT = "Exam scores and later pay of 900 former students."


def _students(n=900, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 100, n)
    return pd.DataFrame({"score": x, "pay <gross>": 20 + 7 * (x >= 60) + rng.normal(0, 3, n)})


def _noise(n=300, seed=1) -> pd.DataFrame:
    return pd.DataFrame(np.random.default_rng(seed).normal(size=(n, 3)), columns=list("abc"))


@pytest.fixture(scope="module")
def results():
    kw = dict(replicas=99, rows="students")
    return [sweep(_noise(), rng=np.random.default_rng(1), replicas=99, name="noise"),
            sweep(_students(), rng=np.random.default_rng(1), name="students", about=ABOUT, **kw)]


@pytest.fixture(scope="module")
def page(results, tmp_path_factory):
    pytest.importorskip("matplotlib", reason="needs natex-discovery[plot]")
    out = tmp_path_factory.mktemp("report")
    return write_report(results, out), out


def test_the_figure_leads_and_one_paragraph_follows(page):
    path, _ = page
    html = path.read_text(encoding="utf-8")
    article = html[html.index("<article"): html.index("</article>")]
    tags = re.findall(r"<(figure|p|details|table)\b", article)
    assert tags[:2] == ["figure", "p"]
    paragraph = re.search(r"</figure>\s*<p>(.*?)</p>", article, re.S).group(1)
    # the dataset first, then the effect, then what makes it causal
    assert paragraph.startswith(ABOUT)
    assert paragraph.index("goes from") < paragraph.index("This is causal if")
    assert len(paragraph.split()) < 110


def test_the_page_is_self_contained_and_escaped(page):
    path, out = page
    html = path.read_text(encoding="utf-8")
    assert "pay <gross>" not in html and "pay &lt;gross&gt;" in html
    assert html.count("data:image/png;base64,") >= 2  # lead and support figure
    assert not re.search(r"(?:src|href)=[\"']https?:", html)
    assert "nan" not in re.sub(r"base64,[A-Za-z0-9+/=]+", "", html).lower().split()


def test_a_table_without_findings_is_named_with_what_was_asked(page, results):
    html = page[0].read_text(encoding="utf-8")
    asked = results[0].asked
    assert asked == int(results[0].tests["p_value"].notna().sum()) > 0
    assert re.search(rf"noise \({asked:,} questions\)", html)


def test_what_does_not_hold_up_is_listed_briefly_with_the_reason(results, tmp_path):
    pytest.importorskip("matplotlib", reason="needs natex-discovery[plot]")
    r = results[1]
    weak = replace(r.findings[0], grade="weak", headline="A jump that fades", checks=[
        Check("sharp", True, "abrupt"), Check("window", False, "the size depends on the window")])
    html = write_report(replace(r, findings=[r.findings[0], weak]), tmp_path).read_text("utf-8")
    assert html.count("<article") == 1
    tail = html[html.index("Did not hold up"):]
    assert "A jump that fades" in tail and "The size depends on the window." in tail
    assert "<img" not in tail[: tail.index("</ul>")]
    md = (tmp_path / "report.md").read_text("utf-8")
    assert md.index("Did not hold up") < md.index("A jump that fades")
    only = write_report(replace(r, findings=[weak]), tmp_path / "only").read_text("utf-8")
    assert "<article" not in only and "No break held up" in only


def test_markdown_and_data_are_written_next_to_the_page(page, results):
    _, out = page
    md = (out / "report.md").read_text(encoding="utf-8")
    first = next(line for line in md.splitlines() if line.startswith("!["))
    image = re.search(r"\((.+?)\)", first).group(1)
    assert (out / image).is_file()
    body = md[md.index("!["):].split("\n\n")
    assert body[1].startswith(ABOUT)
    data = json.loads((out / "students" / "findings.json").read_text(encoding="utf-8"))
    assert data["findings"][0]["test"]["running"] == "score"
    assert len(pd.read_csv(out / "noise" / "tests.csv")) == len(results[0].tests)


def test_without_matplotlib_the_words_are_still_there(results, tmp_path, monkeypatch):
    def missing(*a, **k):
        raise ImportError("needs natex-discovery[plot]")

    monkeypatch.setattr(report_module, "lead_figure", missing)
    html = write_report(results, tmp_path).read_text(encoding="utf-8")
    assert "<img" not in html and "natex-discovery[plot]" in html and "goes from" in html


def test_a_table_without_a_description_is_described_from_its_columns():
    df = _students()
    df["year"] = np.random.default_rng(0).integers(1999, 2015, len(df))
    r = sweep(df, rng=np.random.default_rng(1), replicas=19, rows="students", name="pay.csv")
    assert describe_table(r) == ("The table pay.csv has 900 students and 3 columns, "
                                 "from 1999 to 2014.")


def test_tables_are_found_in_folders_and_plans(tmp_path):
    (tmp_path / "deep").mkdir()
    _noise().to_csv(tmp_path / "a.csv", index=False)
    _students().to_csv(tmp_path / "deep" / "b.tsv", index=False, sep="\t")
    (tmp_path / "readme.txt").write_text("not a table")
    assert [t.path.name for t in find_tables([tmp_path])] == ["a.csv", "b.tsv"]
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps([{"file": "deep/b.tsv", "name": "Pay", "about": ABOUT,
                                 "rows": "students", "at": [["score", 60, "the pass mark"]]}]))
    (t,) = find_tables([plan])
    assert t.path == tmp_path / "deep" / "b.tsv" and t.name == "Pay"
    assert t.options == {"about": ABOUT, "rows": "students",
                         "at": [("score", 60, "the pass mark")]}
    with pytest.raises(ValueError, match="colour"):
        plan.write_text(json.dumps([{"file": "deep/b.tsv", "colour": "red"}]))
        find_tables([plan])


@pytest.mark.parametrize("sep,encoding", [(",", "utf-8"), (";", "latin-1"), ("\t", "utf-8-sig")])
def test_ordinary_exports_can_be_read(tmp_path, sep, encoding):
    df = pd.DataFrame({"Größe": [1.5, 2.5, 3.5], "naïve": ["a", "b", "c"]})
    df.to_csv(tmp_path / "t.csv", index=False, sep=sep, encoding=encoding)
    pd.testing.assert_frame_equal(read_table(tmp_path / "t.csv"), df)


def test_the_command_writes_a_page_for_a_folder(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    _students().to_csv(data / "students.csv", index=False)
    _noise().to_csv(data / "noise.csv", index=False)
    (data / "broken.csv").write_bytes(b"")
    out = tmp_path / "out"
    r = CliRunner().invoke(app, ["sweep", str(data), "--out", str(out), "--replicas", "99",
                                 "--workers", "1", "--rows", "students"])
    assert r.exit_code == 0, r.output
    assert "students.csv" in r.output and "A jump in pay" in r.output
    assert "broken.csv" in r.output  # named, but it does not stop the run
    for name in ("report.html", "report.md", "students/findings.json", "noise/tests.csv"):
        assert (out / name).is_file()
    assert "broken.csv" in (out / "report.html").read_text(encoding="utf-8")


def test_a_cutoff_known_in_advance_can_be_named_on_the_command_line(tmp_path):
    _students().to_csv(tmp_path / "s.csv", index=False)
    r = CliRunner().invoke(app, ["sweep", str(tmp_path / "s.csv"), "--out", str(tmp_path / "o"),
                                 "--at", "score=60=the pass mark", "--replicas", "99"])
    assert r.exit_code == 0, r.output
    text = (tmp_path / "o" / "report.md").read_text(encoding="utf-8")
    assert "the point named in advance: the pass mark" in text


def test_a_stretch_of_time_can_be_named_on_the_command_line(tmp_path):
    rng = np.random.default_rng(0)
    day = pd.Timestamp("2018-01-01") + pd.to_timedelta(rng.integers(0, 1461, 1500), unit="D")
    on = (day >= "2020-03-16") & (day <= "2020-05-31")
    pd.DataFrame({"date": day, "minutes": 20 + 4 * rng.gamma(3, 1, day.size) + 9 * on}).to_csv(
        tmp_path / "s.csv", index=False)
    r = CliRunner().invoke(app, ["sweep", str(tmp_path / "s.csv"), "--out", str(tmp_path / "o"),
                                 "--at", "date=2020-03-16..2020-05-31=first lockdown",
                                 "--replicas", "99", "--rows", "visits"])
    assert r.exit_code == 0, r.output
    assert "A temporary rise in minutes from 2020-03-16 to 2020-05-31" in r.output
    text = (tmp_path / "o" / "report.md").read_text(encoding="utf-8")
    assert "That is the time named in advance: first lockdown." in text
    f = json.loads((tmp_path / "o" / "s" / "findings.json").read_text(encoding="utf-8"))
    assert f["findings"][0]["test"]["end"] == pytest.approx(2020.4153, abs=1e-3)


def test_an_outcome_can_be_named_so_that_fewer_questions_are_asked(tmp_path):
    df = _students().rename(columns={"pay <gross>": "pay"})
    df["club"] = np.random.default_rng(1).choice(["chess", "choir", "judo"], len(df))
    df.to_csv(tmp_path / "s.csv", index=False)
    asked = {}
    for args in ([], ["--outcome", "pay"], ["--outcome", "club"]):
        r = CliRunner().invoke(app, ["sweep", str(tmp_path / "s.csv"), "--out",
                                     str(tmp_path / "o"), "--replicas", "99", *args])
        assert r.exit_code == 0, r.output
        tests = pd.read_csv(tmp_path / "o" / "s" / "tests.csv")
        asked["".join(args)] = set(tests.target)
        assert ("A jump in pay" in r.output) == ("club" not in args)
    assert asked["--outcomepay"] < asked[""] and "pay" in asked["--outcomepay"]
    assert {"club = chess", "club = choir", "club = judo"} <= asked["--outcomeclub"]


@pytest.mark.parametrize("args", [
    ["--at", "score"], ["--at", "nothing=3"], ["--outcome", "nothing"]])
def test_a_wrong_name_is_an_error_message(tmp_path, args):
    _students().to_csv(tmp_path / "s.csv", index=False)
    r = CliRunner().invoke(app, ["sweep", str(tmp_path / "s.csv"), "--out",
                                 str(tmp_path / "o"), *args])
    assert r.exit_code == 2 and args[0] in r.output and "Traceback" not in r.output


def test_a_missing_file_is_an_error_message(tmp_path):
    r = CliRunner().invoke(app, ["sweep", str(tmp_path / "no.csv")])
    assert r.exit_code == 2 and "no.csv" in r.output and isinstance(r.exception, SystemExit)


def test_same_names_do_not_overwrite_each_other(tmp_path, results):
    out = write_report([results[0], results[0]], tmp_path, figures=False).parent
    assert sorted(p.name for p in Path(out).iterdir() if p.is_dir()) == ["noise", "noise-2"]
