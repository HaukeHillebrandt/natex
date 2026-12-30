"""Documentation contract for the known-cutoff kink-design surface."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_kink_method_card_covers_estimands_and_sign_convention():
    path = ROOT / "docs" / "method_cards" / "kink.md"
    assert path.is_file()
    text = path.read_text(encoding="utf-8")
    low = " ".join(text.lower().split())
    for phrase in (
        "right-minus-left",
        "sharp rkd",
        "fuzzy rkd",
        "sharp dik",
        "fuzzy dik",
        "fieller",
        "hc1",
        "cr1",
    ):
        assert phrase in low


def test_kink_method_card_states_paper_and_identification_boundaries():
    text = (ROOT / "docs" / "method_cards" / "kink.md").read_text(encoding="utf-8")
    low = " ".join(text.lower().split())
    assert "dp18313" in low
    assert "known cutoff" in low or "known-cutoff" in low
    assert "no automatic" in low and "bandwidth" in low
    assert "composition" in low and "same-sign" in low
    assert "parallel" in low and "time-stable" in low
    assert "smoothing bias" in low


def test_readme_teaches_kink_cli_and_python_api():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    for marker in (
        "natex kink",
        "regression_kink",
        "difference_in_kinks",
        "--policy-kink",
        "--policy-kink-change",
        "docs/method_cards/kink.md",
    ):
        assert marker in text


def test_agent_card_lists_kink_command_and_method_card():
    text = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert "`kink`" in text
    assert "docs/method_cards/kink.md" in text


def test_discover_skill_points_agents_at_known_cutoff_kink_designs():
    path = ROOT / "skills" / "discover-natural-experiments" / "SKILL.md"
    text = path.read_text(encoding="utf-8")
    assert "natex kink" in text
    assert "docs/method_cards/kink.md" in text
    low = " ".join(text.lower().split())
    assert "known" in low and "cutoff" in low


def test_kink_status_records_green_gate_and_deliberate_boundaries():
    path = ROOT / "docs" / "status" / "phase-kinks.md"
    assert path.is_file()
    text = path.read_text(encoding="utf-8")
    assert "uv run pytest -q" in text
    assert "uv run ruff check src tests" in text
    assert "known-cutoff" in text
    assert "fuzzy DiK" in text


def test_the_epoch_case_study_counts_the_series_it_tried():
    """GPQA was called a dated bend at p = 0.020, the best of four series. The table must give
    Holm's correction of its own p-values, and no verdict may claim more than that supports."""
    text = (ROOT / "docs/case_studies/epoch-kinks.md").read_text(encoding="utf-8")
    table = text.split("## Headline table")[1].split("\n\n")[1].splitlines()
    head = [c.strip() for c in table[0].strip("|").split("|")]
    rows = [dict(zip(head, (c.strip() for c in r.strip("|").split("|")))) for r in table[2:]]
    raw = [float(r["calibrated p"].split()[0]) for r in rows]
    order, floor, corrected = sorted(range(len(raw)), key=raw.__getitem__), 0.0, {}
    for rank, i in enumerate(order):
        floor = max(floor, min(1.0, (len(raw) - rank) * raw[i]))
        corrected[i] = floor
    for i, r in enumerate(rows):
        assert float(r["p corrected for 4 series"]) == pytest.approx(corrected[i], abs=0.001)
        if corrected[i] > 0.05:
            assert r["verdict"] in ("suggestive, not established", "era bend, not dated",
                                    "null", "inconclusive")
