"""The survey page opens with what the search found, figure first; the methods follow.

Contract under test: ``survey()`` runs the exhaustive search and writes one
self-contained ``report.html`` (no optional template engine needed) and the same
text as ``report.md``. Below the findings every method family has a verdict, a
reason and, one click away, its numbers; analyst overrides are recorded. The words
"nan" and "None" never reach a page, numbers are written for readers (2012, not
2.01e+03), and both files can be written again from ``survey.json`` alone.
"""

import json
import re
import sys

import numpy as np
import pandas as pd
import pytest

from natex.survey import survey
from natex.survey.registry import FAMILIES, FAMILY_ORDER
from natex.survey.report import LABELS, SURVEY_BANNER, write_survey_report
from natex.words import capitalized


def _trap_words(text: str) -> list[str]:
    """Napkin trap words: the word nan (any case) and the exact word None."""
    return re.findall(r"(?i)\bnan\b", text) + re.findall(r"\bNone\b", text)


def _plain_cross_section(seed=0, n=200):
    """Pure rng normals x0..x3: no binary column, no panel, nothing to run."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(size=(n, 4)), columns=[f"x{i}" for i in range(4)])


def _students(n=600, seed=0):
    rng = np.random.default_rng(seed)
    score = rng.uniform(0, 100, n)
    return pd.DataFrame({"score": score, "pay": 20 + 7 * (score >= 60) + rng.normal(0, 3, n)})


@pytest.fixture(scope="module")
def surveyed(tmp_path_factory):
    out = tmp_path_factory.mktemp("survey")
    res = survey(_students(), rng=np.random.default_rng(0), out_dir=out, replicas=99,
                 context="Exam scores and later pay of 600 former students.", seed=0)
    return res, out


def _fam(name, status):
    """Doctored JSON-native FamilyResult dict with deliberate None values."""
    return {
        "family": name,
        "status": status,
        "reason": f"doctored {status.replace('_', ' ')} outcome",
        "applicability": {
            "run": status in ("credible", "null", "inconclusive", "failed"),
            "reason": "all requirements met",
            "heuristic": {
                "status": "applicable", "reason": "all requirements met", "unmet": [],
            },
            "config_hints": {
                "cutoffs": [], "instruments": [], "thresholds": [],
                "treated_unit": None, "t0": None,
            },
            "override": None,
            "guidance_error": None,
        },
        "key_numbers": {"tau": 1.25, "p_value": None},
        "diagnostics": {"caveats": [FAMILIES[name].caveat], "n_used": 42, "missing": None},
        "figures": {},
        "no_figure_reason": "no figure: doctored result",
        "details_path": None,
        "error": None,
    }


def _doctored_result():
    """All seven families with one family per status across the 5-value set,
    a recorded kink override, and a failed family carrying an error."""
    statuses = dict(rdd="credible", did="null", kink="needs_input", iv="failed",
                    sc="skipped", bunching="inconclusive", dee="skipped")
    families = {n: _fam(n, statuses[n]) for n in FAMILY_ORDER}
    families["kink"]["applicability"]["override"] = {
        "heuristic_said": False,
        "analyst_said": True,
        "reason": "the context names a plausible cutoff",
    }
    families["iv"]["error"] = "doctored failure message"
    return {
        "families": families,
        "coverage": {"ran": ["rdd", "did", "iv", "bunching"], "not_run": {},
                     "rdd": None, "did": None},
        "dataset": {"source": "doctored.csv", "n_rows": 100, "n_cols": 5,
                    "columns_truncated": ["a", "b"], "time_column": None,
                    "time_range": None},
        "natex_version": "0.0.0-test",
        "seed": None,
        "created": "2026-07-17T00:00:00+00:00",
        "context": None,
        "guidance_log_path": None,
        "report_html": None,
        "report_md": None,
    }


def test_the_survey_opens_with_the_figure_of_the_clearest_finding(surveyed):
    pytest.importorskip("matplotlib")
    res, out = surveyed
    html = (out / "report.html").read_text(encoding="utf-8")
    first = html[html.index("<article"):]
    assert re.findall(r"<(figure|p)\b", first)[:2] == ["figure", "p"]
    paragraph = re.search(r"</figure>\s*<p>(.*?)</p>", first, re.S).group(1)
    assert paragraph.startswith("Exam scores and later pay")
    assert "A jump in pay at score = 60" in html
    assert html.index("A jump in pay") < html.index("What each method says")
    assert (out / res.search["findings"][0]["figure"]).is_file()
    assert res.search["findings"][0]["headline"] == "A jump in pay at score = 60"


def _with_an_empty_search(status, **rdd):
    """A survey whose search found nothing, while the discontinuity method has this status."""
    result = _doctored_result()
    result["families"]["rdd"] |= {"status": status, "reason": "aid jumps at a + b = 100"} | rdd
    result["families"]["dee"]["status"] = status  # a check, which never opens a page
    result["search"] = {"title": "scores.csv", "summary": "0 findings · 12 questions asked",
                        "findings": [], "nothing": "No break in these data stands out from chance.",
                        "how": []}
    return result


def test_what_a_method_found_opens_the_page_when_the_search_found_nothing(tmp_path):
    """The page said "No break in these data stands out from chance", and right below it a method
    was credible."""
    (tmp_path / "jump.png").write_bytes(b"a picture")
    figures = {"A jump in pay at a + b = 100": "jump.png", "How aid changes": "jump.png"}
    result = _with_an_empty_search("credible", figures=figures) | {"context": "Pupils in 2020."}
    html = write_survey_report(result, tmp_path).read_text(encoding="utf-8")
    first, rest = html[html.index("<article"):].split("</article>", 1)
    assert re.findall(r"<(figure|p)\b", first)[:2] == ["figure", "p"]
    assert "<p>Pupils in 2020. Aid jumps at a + b = 100. " + FAMILIES["rdd"].caveat in first
    assert "1 finding by regression discontinuity, none by the search · 12 questions asked" in html
    assert "stands out from chance" not in html and "<article" not in rest
    assert '<details id="rdd">' in rest  # its first figure is on top already
    text = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert text.index("![A jump in pay at a + b = 100](jump.png)") < text.index("## What each")
    # without the search nothing is said about it
    html = write_survey_report(result | {"search": None}, tmp_path).read_text(encoding="utf-8")
    assert "1 finding by regression discontinuity · only the individual methods were run" in html
    # two methods that find something both open the page
    result["families"]["kink"] = result["families"]["rdd"] | {"reason": "pay bends at a = 50"}
    html = write_survey_report(result, tmp_path).read_text(encoding="utf-8")
    assert "2 findings by regression discontinuity and regression kink, none by the search" in html
    assert html.count("<article") == 2


def test_a_usable_design_without_an_effect_is_told_beside_the_empty_search(tmp_path):
    html = write_survey_report(_with_an_empty_search("design"), tmp_path).read_text("utf-8")
    assert ("<p>The search: no break in these data stands out from chance. Regression "
            "discontinuity found a usable design: Aid jumps at a + b = 100.</p>") in html
    assert "0 findings · 12 questions asked" in html and "<article" not in html


def test_a_slanted_rule_that_only_a_method_finds_opens_the_survey(tmp_path):
    """Aid from 120 points in two tests together on. Along each test alone the share of pupils with
    aid rises slowly, so the search is right to find nothing."""
    pytest.importorskip("matplotlib")
    rng = np.random.default_rng(5)
    reading, maths = rng.uniform(20, 100, (2, 1000)).round(1)
    aid = (rng.random(1000) < np.where(reading + maths >= 120, 0.9, 0.1)).astype(int)
    pay = (200 + 0.9 * (reading + maths) + 60 * aid + rng.normal(0, 60, 1000)).round(1)
    res = survey(pd.DataFrame({"reading": reading, "maths": maths, "aid": aid, "pay": pay}),
                 rng=np.random.default_rng(0), out_dir=tmp_path, outcomes=["pay"], seed=0)
    assert res.search["findings"] == [] and res.families["rdd"].status == "credible"
    html = (tmp_path / "report.html").read_text(encoding="utf-8")
    first = html[html.index("<article"):html.index("</article>")]
    assert re.findall(r"<(figure|p)\b", first)[:2] == ["figure", "p"]
    assert "A jump in pay at reading + 0." in first and "stands out from chance" not in html


def test_the_page_needs_no_template_engine_and_loads_nothing(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "jinja2", None)
    res = survey(_plain_cross_section(), rng=np.random.default_rng(1), out_dir=tmp_path,
                 replicas=19)
    html = (tmp_path / "report.html").read_text(encoding="utf-8")
    md = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert (res.report_html, res.report_md) == ("report.html", "report.md")
    for text in (html, md):
        assert SURVEY_BANNER in text and capitalized(res.families["kink"].reason) in text
        assert all(family.title in text for family in FAMILIES.values())
        assert _trap_words(text) == []
    assert not re.search(r"(?:src|href)=[\"']https?:|<link|<script", html)
    saved = json.loads((tmp_path / "survey.json").read_text(encoding="utf-8"))
    assert (saved["report_html"], saved["report_md"]) == ("report.html", "report.md")


def test_every_status_has_a_label_and_every_family_an_address(tmp_path):
    html = write_survey_report(_doctored_result(), tmp_path).read_text(encoding="utf-8")
    for name, fam in _doctored_result()["families"].items():
        assert f'id="{name}"' in html and LABELS[fam["status"]] in html
    assert _trap_words(html) == []
    assert "doctored failure message" in html


def test_an_override_is_told_with_both_opinions(tmp_path):
    write_survey_report(_doctored_result(), tmp_path)
    for name in ("report.md", "report.html"):
        text = (tmp_path / name).read_text(encoding="utf-8")
        assert "the context names a plausible cutoff" in text
        assert "The analyst decided to run it although the rules said no" in text


def test_numbers_are_written_for_readers(tmp_path):
    result = _doctored_result()
    result["families"]["rdd"]["key_numbers"] = {
        "cutoff": 2012, "rows used": 12345, "p_value": 3e-7, "interval": [0.2, 0.61]}
    write_survey_report(result, tmp_path)
    md = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "| cutoff | 2012 |" in md and "| rows used | 12,345 |" in md
    assert "| p value | 3e-7 |" in md and "| interval | 0.2 to 0.61 |" in md


def test_both_files_can_be_written_again_from_the_saved_survey(surveyed, tmp_path):
    _, out = surveyed
    saved = json.loads((out / "survey.json").read_text(encoding="utf-8"))
    write_survey_report(saved, tmp_path)
    assert (tmp_path / "report.md").read_text("utf-8") == (out / "report.md").read_text("utf-8")
    again = write_survey_report(saved, out).read_text("utf-8")
    assert again.count("<article") == len(saved["search"]["findings"])


def test_rows_of_details_become_a_table(tmp_path):
    """A result per outcome is a table, never a one-line dump; missing numbers are a dash.
    What a row lists itself stays in the file of the family: it made rows a page high."""
    result = _doctored_result()
    result["families"]["rdd"]["diagnostics"] |= {
        "effects": [{"outcome": "spend", "effect": 0.42, "low": 0.22, "high": 0.62},
                    {"outcome": "hours", "effect": None, "low": None, "high": None}],
        "effects_by_outcome": {"spend": {"2sls": {"tau": 0.5}}},
        "designs": [
            {"treatment": "grant", "cutoff": 60.0, "effect": None,
             "outcomes": [{"outcome": f"o{i}", "estimate": i} for i in range(50)]},
            {"treatment": "loan", "cutoff": 1500.0, "effect": -0.25, "outcomes": []}]}
    html = write_survey_report(result, tmp_path).read_text("utf-8")
    md = (tmp_path / "report.md").read_text("utf-8")
    assert "| spend | 0.42 | 0.22 | 0.62 |" in md and "| hours | — | — | — |" in md
    assert "| grant | 60 | — |" in md and "| loan | 1500 | \u22120.25 |" in md
    assert "<td>spend</td>" in html and "<td>hours</td>" in html
    assert not re.search(r"\| outcomes \||>outcomes<|o49|by.outcome", md + html)
    assert _trap_words(html) == [] and _trap_words(md) == []


def test_a_check_is_not_called_a_design(tmp_path):
    result = _doctored_result()
    result["families"]["dee"]["status"] = "design"
    write_survey_report(result, tmp_path)
    assert " check done |" in (tmp_path / "report.md").read_text("utf-8")


def test_the_page_says_how_the_table_was_read_and_what_was_left_out(tmp_path):
    result = _doctored_result()
    result["dataset"] |= {
        "read_as": {"paid": "yes/no"}, "not_searched_along": {"id": "a code that names rows"},
        "preparation": ["drop columns: ['empty']"], "advice_not_used": ["plan: no such column"]}
    write_survey_report(result, tmp_path)
    md = (tmp_path / "report.md").read_text("utf-8")
    for line in ("Read as: paid: yes/no.", "The methods did not look along: id: a code",
                 "Prepared for the methods: drop columns", "Advice that was not used: plan"):
        assert line in md
