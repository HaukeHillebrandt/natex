"""The page shared by all reports is made from a plain dictionary, figure first."""

import json
import re

import pytest

from natex.report.page import write_page
from natex.words import any_of, format_number

PNG = b"\x89PNG\r\n\x1a\n not really a picture"


def _page() -> dict:
    return {
        "title": "Rents <2024>",
        "summary": "1 finding · 12 questions asked",
        "findings": [{
            "headline": "A drop in rent at size = 50", "paragraph": "The data. Rent falls <here>.",
            "alt": "A drop in rent", "grade": "strong", "table": "rents.csv",
            "verdict": "Strong evidence: 5 of 6 checks passed", "also": ["A drop in price"],
            "checks": [[True, "sharp", "abrupt"], [False, "window", "depends on the window"],
                       [None, "sorting", "too few rows"]],
            "p": "p = 0.0004", "figure": "rents/figures/01_lead.png",
            "more": "rents/figures/01_support.png",
        }],
        "doubtful": [["A jump in fees", "The size depends on the window"]],
        "methods": [
            {"name": "iv", "title": "Instruments", "about": "Uses a lottery.", "status": "design",
             "label": "usable design", "reason": "The lottery moves enrolment, but no outcome "
                                                 "moved",
             "figures": [{"path": "figures/iv.png", "caption": "First stage"}],
             "numbers": [["first-stage F", "31"]],
             "tables": [{"title": "Effects", "columns": ["outcome", "effect"],
                         "rows": [["pay", "0.4"], ["a|b", "—"]]}],
             "notes": ["Exclusion cannot be tested."], "error": ""},
            {"name": "sc", "title": "Synthetic control", "about": "", "status": "skipped",
             "label": "skipped", "reason": "no panel", "figures": [], "numbers": [], "tables": [],
             "notes": [], "error": ""},
        ],
        "how": ["Every column was tested."],
        "accounts": [{"table": "rents.csv", "text": "12 questions", "lines": ["id: not used"]}],
        "run": "natex 1.0, seed 0",
    }


@pytest.fixture
def folder(tmp_path):
    for name in ("rents/figures/01_lead.png", "rents/figures/01_support.png", "figures/iv.png"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(PNG)
    return tmp_path


def test_the_figure_is_the_first_thing_and_details_are_one_click_away(folder):
    html = write_page(_page(), folder).read_text("utf-8")
    body = html[html.index("<main>"):]
    assert re.findall(r"<(figure|p|details|table)\b", body[body.index("<article"):])[:3] == [
        "figure", "p", "p"]  # the picture, the paragraph, what else happened there
    assert body.index("<article") < body.index("What each method says") < body.index(
        "How this was searched")
    assert html.count("data:image/png;base64,") == 3
    assert not re.search(r"(?:src|href)=[\"']https?:|<script|<link", html)
    assert "Rents <2024>" not in html and "falls &lt;here&gt;" in html


def test_every_method_has_a_verdict_a_reason_and_an_address(folder):
    html = write_page(_page(), folder).read_text("utf-8")
    for name, label in (("iv", "usable design"), ("sc", "skipped")):
        assert f'href="#{name}"' in html and f'id="{name}"' in html and label in html
    assert "Exclusion cannot be tested." in html


def test_markdown_says_the_same_with_linked_figures(folder):
    write_page(_page(), folder)
    md = (folder / "report.md").read_text("utf-8")
    assert md.index("![A drop in rent at size = "
                    "50](rents/figures/01_lead.png)") < md.index("Rent falls")
    assert "| Instruments | ◐ usable design |" in md
    assert "a\\|b" in md  # a pipe in a cell does not break the table
    assert "![First stage](figures/iv.png)" in md


def test_a_saved_page_can_be_written_again_and_missing_figures_are_named(folder, tmp_path):
    first = write_page(_page(), folder).read_text("utf-8")
    again = write_page(json.loads(json.dumps(_page())), folder).read_text("utf-8")
    assert again == first
    bare = write_page(_page(), tmp_path / "elsewhere").read_text("utf-8")
    assert "<img" not in bare and "01_lead.png" in bare


def test_a_page_without_findings_says_so(tmp_path):
    page = {"title": "t", "summary": "s", "findings": [], "nothing": "No break stands out."}
    html = write_page(page, tmp_path).read_text("utf-8")
    assert "No break stands out." in html and "<article" not in html


@pytest.mark.parametrize("x,text", [
    (2012, "2012"), (1234.4, "1234"), (12345, "12,345"), (1e25, "1e25"), (3.42e25, "3.4e25"),
    (3e-7, "3e-7"), (0.0004, "0.0004"), (2.5e6, "2.5 million"), (-0.031, "\u22120.031"),
    (0.0, "0"), (float("nan"), "n/a"), (1.0, "1"), (64.02, "64"), (99.99, "100"),
    (4.25, "4.25"), (4.2371, "4.2"),
])
def test_numbers_are_written_for_readers(x, text):
    assert format_number(x) == text


def test_lists_are_written_for_readers():
    assert any_of(["A"]) == "A" and any_of(["A", "B"]) == "A or B"
    assert any_of(["A", "B", "C"]) == "A, B or C"
    assert any_of(list("ABCDEF")) == "A, B, C or 3 more"
