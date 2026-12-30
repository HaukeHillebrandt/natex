"""Text contracts for the agent skills in ``skills/`` (phase skills-docs tasks 2-4).

Dependency-free: frontmatter is parsed with a tiny splitter (single-line
``key: value`` pairs only — the authoring house rule keeps ``description``
on ONE line), never pyyaml. ``SKILL_DIRS`` starts with the discover skill;
tasks 3 and 4 append their directory name as their failing-test-first step.
Generic text helpers are shared with ``tests/test_agent_docs.py`` via
``tests/doc_helpers.py``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from doc_helpers import (
    ROOT,
    commands_taught,
    flat,
    json_blocks,
    registered_commands,
)

from natex.llm.backends import TASKS

SKILLS = ROOT / "skills"

SKILL_DIRS = [
    "discover-natural-experiments",
    "natex-write-paper",
    "natex-lit-review",
    "natex-survey",
    "natex-sweep",
]

KEBAB = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")

DISCOVER = "discover-natural-experiments"
PAPER = "natex-write-paper"
LIT = "natex-lit-review"
SURVEY = "natex-survey"


def frontmatter(path: Path) -> tuple[dict[str, str], str]:
    """Parse leading '---' YAML block: single-line 'key: value' pairs only.

    Returns (meta, body). Raises AssertionError on malformed frontmatter.
    """
    text = path.read_text(encoding="utf-8")
    assert text.startswith("---\n"), f"{path}: missing frontmatter"
    end = text.index("\n---", 4)
    meta = {}
    for line in text[4:end].splitlines():
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    return meta, text[end + 4 :]


def skill_path(d: str) -> Path:
    return SKILLS / d / "SKILL.md"


def body_of(d: str) -> str:
    _, body = frontmatter(skill_path(d))
    return body


def test_help_parser_sanity():
    """Guard the --help parser itself: the known commands must all be found."""
    cmds = registered_commands()
    expected = {
        "datasets",
        "fetch-data",
        "study",
        "discover",
        "debias",
        "instruments",
        "donors",
        "paper",
        "brief",
    }
    assert expected <= cmds, f"help parser lost commands: {sorted(expected - cmds)}"


# --- shared contracts, every skill directory --------------------------------


@pytest.mark.parametrize("d", SKILL_DIRS)
def test_skill_file_exists(d):
    assert skill_path(d).exists(), f"missing skills/{d}/SKILL.md"


@pytest.mark.parametrize("d", SKILL_DIRS)
def test_frontmatter_name_matches_dir(d):
    meta, _ = frontmatter(skill_path(d))
    assert meta.get("name") == d
    assert KEBAB.match(meta["name"]), f"skill name not kebab-case: {meta['name']!r}"


@pytest.mark.parametrize("d", SKILL_DIRS)
def test_description_is_one_paragraph_with_triggers(d):
    meta, _ = frontmatter(skill_path(d))
    desc = meta.get("description", "")
    assert desc, f"skills/{d}: empty description"
    assert "\n" not in desc
    assert len(desc) > 100, f"skills/{d}: description too short to carry triggers"


@pytest.mark.parametrize("d", SKILL_DIRS)
def test_safety_warnings_present(d):
    low = flat(body_of(d)).lower()
    for phrase in ("never fabricate", "validation battery", "ai-generated", "verify"):
        assert phrase in low, f"skills/{d}: missing safety phrase {phrase!r}"


@pytest.mark.parametrize("d", SKILL_DIRS)
def test_only_real_cli_commands_are_taught(d):
    unknown = commands_taught(body_of(d)) - registered_commands()
    assert not unknown, f"skills/{d} teaches unregistered natex commands: {sorted(unknown)}"


# --- discover-natural-experiments specifics ---------------------------------


def test_discover_skill_triggers():
    meta, _ = frontmatter(skill_path(DISCOVER))
    desc = meta["description"]
    assert "find natural experiments in this dataset" in desc
    assert "discover RDDs" in desc


def test_discover_skill_install_paths():
    body = body_of(DISCOVER)
    assert "uv add git+https://github.com/HaukeHillebrandt/natex" in body
    assert "uv sync" in body


def test_discover_skill_serves_protocol():
    text = flat(body_of(DISCOVER))
    markers = [
        "--backend agent",
        "guidance/requests",
        "guidance/responses",
        "schema_hint",
        "respond_to",
        "intake_report.json",
        "natex discover --plan",
        "results.json",
    ]
    pos = -1
    for marker in markers:
        nxt = text.find(marker)
        assert nxt != -1, f"missing protocol marker {marker!r}"
        assert nxt > pos, f"protocol marker {marker!r} appears out of workflow order"
        pos = nxt
    for task in TASKS:
        assert task in text, f"missing guidance task name {task!r}"


def test_discover_skill_example_json_parses():
    blocks = json_blocks(body_of(DISCOVER))
    assert len(blocks) >= 2, "need at least a worked request and a worked response example"
    parsed = [json.loads(b) for b in blocks]
    request_keys = {"task", "payload", "schema_hint", "instructions", "respond_to"}
    assert any(
        request_keys <= set(p) for p in parsed if isinstance(p, dict)
    ), "no example request JSON carries all five protocol keys"


def test_discover_skill_states_honest_inference():
    low = flat(body_of(DISCOVER)).lower()
    for phrase in (
        "fitted-null monte carlo",
        "not exact",
        "+1-rank",
        "weak_instrument",
        "honest split",
        "advisory",
        "discovery",
        "estimation",
    ):
        assert phrase in low, f"missing honest-inference phrase {phrase!r}"


# --- natex-write-paper specifics ---------------------------------------------


def test_paper_skill_triggers():
    meta, _ = frontmatter(skill_path(PAPER))
    assert "write up the discovery as a paper" in meta["description"]


def test_paper_skill_commands():
    body = body_of(PAPER)
    assert "natex paper --bundle" in body
    assert "--format md" in body
    assert "--format latex" in body
    assert "tectonic" in body


def test_paper_skill_quotes_real_banner():
    from natex.report.paper import BANNER

    assert BANNER in flat(body_of(PAPER)), "skill must quote the AI-draft banner verbatim"


def test_paper_skill_google_docs_route_is_manual():
    text = flat(body_of(PAPER))
    assert "Google Docs" in text
    assert "Google Drive" in text
    assert "does not integrate" in text.lower()


def test_paper_skill_review_requirements():
    text = flat(body_of(PAPER))
    assert "results.json" in text
    assert "every number" in text


def test_paper_skill_names_both_bundle_files():
    """F-D4: a plan-mode bundle (the sibling discover skill's own flow)
    contains discover_report.json and never results.json, so the verify-
    numbers instruction must name BOTH files."""
    text = flat(body_of(PAPER))
    assert "discover_report.json" in text, (
        "natex-write-paper must name discover_report.json for plan bundles"
    )


def test_lit_skill_names_both_bundle_files():
    """F-D4, same contract for the lit-review skill's brief source."""
    text = flat(body_of(LIT))
    assert "results.json" in text
    assert "discover_report.json" in text, (
        "natex-lit-review must name discover_report.json for plan bundles"
    )


# --- natex-lit-review specifics ------------------------------------------------


def test_lit_skill_triggers():
    meta, _ = frontmatter(skill_path(LIT))
    assert "literature review for my discovery" in meta["description"]


def test_lit_skill_brief_generation():
    body = body_of(LIT)
    assert "natex brief --bundle" in body, "CLI route missing"
    assert "research_brief" in body, "Python API route missing"
    assert "research-brief.md" in body


def test_lit_skill_handoff_and_merge():
    low = flat(body_of(LIT)).lower()
    assert "deep research" in low or "deep-research" in low
    assert "related work" in low
    assert "citation" in low


def test_lit_skill_vetting_warning():
    low = flat(body_of(LIT)).lower()
    assert "verify" in low
    assert "never fabricate" in low
    assert "every citation" in low


# --- natex-sweep specifics ----------------------------------------------------


def test_sweep_skill_teaches_plan_refutation_and_figure_first(tmp_path):
    """Its example plan must be one the command accepts."""
    from natex.sweep.tables import find_tables

    meta, body = frontmatter(skill_path("natex-sweep"))
    for phrase in ("find causal evidence in this data", "go through all these datasets"):
        assert phrase in meta["description"]
    (plan,) = json_blocks(body)
    path = tmp_path / "plan.json"
    path.write_text(plan)
    (table,) = find_tables([path])
    assert table.options["rows"] == "applications" and table.options["at"]
    low = flat(body).lower()
    assert low.index("## 3. try to refute") < low.index("## 4. write it up, figure first")
    for word in ("findings.json", "tests.csv", "report.html", "did not hold up"):
        assert word in low


# --- natex-survey specifics ---------------------------------------------------


def test_survey_skill_contract():
    """Plan task 11: triggers, parsing JSON examples, the guidance task name,
    the seven families, the verbatim report banner, and the config-not-
    statistics rule (shared contracts — kebab name, one-line description,
    commands taught, safety phrases — run via SKILL_DIRS)."""
    from natex.survey.report import SURVEY_BANNER
    from natex.survey.registry import FAMILY_ORDER

    meta, body = frontmatter(skill_path(SURVEY))
    desc = meta["description"]
    assert "survey" in desc.lower()
    for phrase in (
        "survey this dataset for natural experiments",
        "run natex against this dataset",
        "which quasi-experimental designs apply to this data",
        "one-command natex report",
    ):
        assert phrase in desc, f"missing trigger phrase {phrase!r}"

    for block in json_blocks(body):
        json.loads(block)  # every ```json example must parse

    text = flat(body)
    assert "method_applicability" in text
    assert "guidance" in text
    assert "natex survey" in commands_taught(body) or "natex survey" in text
    assert "survey" in commands_taught(body), "the skill must teach the survey command"
    for family in FAMILY_ORDER:
        assert family in text.lower(), f"missing family {family!r}"
    assert SURVEY_BANNER in text, "skill must quote the report banner verbatim"
    assert "never statistics" in text.lower(), "missing the config-not-statistics rule"
