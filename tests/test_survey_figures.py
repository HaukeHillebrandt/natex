"""Every family shows its result: a caption in words and a picture of numbers it computed.

The families hand over arrays; drawing must not read, scan or fit anything again, must
never change a verdict, and must say why when there is nothing to see.
"""

import importlib.util

import numpy as np
import pandas as pd
import pytest

from natex.survey import figures as survey_figures
from natex.survey import survey
from natex.survey.figures import render_family_figures


def _lines(x, y, c, h):
    sides = ((x < c) & (x > c - h), (x >= c) & (x < c + h))
    return tuple(np.polyfit(x[s] - c, y[s], 1)[::-1] for s in sides)


def _rdd(moved=True):
    rng = np.random.default_rng(3)
    x = rng.uniform(0, 100, 600)
    t = (rng.random(600) < np.where(x >= 60, 0.92, 0.06)).astype(float)
    y = 30 + 6 * t * moved + rng.normal(0, 5, 600)
    return {"designs": [{
        "treatment": "aid", "treatment_values": t, "treatment_lines": _lines(x, t, 60, 20),
        "treatment_bandwidth": 20.0, "running": ["score"], "running_values": x,
        "running_scale": "linear", "cutoff": 60.0, "where": "score = 60",
        "status": "credible" if moved else "design",
        "outcomes": [{"name": "pay", "values": y, "lines": _lines(x, y, 60, 20),
                      "bandwidth": 20.0, "effect": 6.0 * moved, "p_corrected": 1e-9 if moved
                      else 0.7, "moved": moved}]}]}


def _iv():
    x = np.linspace(-2, 2, 9)
    side = {"x": x, "mean": x, "low": x - 0.2, "high": x + 0.2, "label": [""] * 9,
            "line": (np.array([-2.0, 2.0]), np.array([-2.0, 2.0]))}
    moved = [("school", 0.5, "treatment"), ("wage", 0.4, "outcome"), ("age", 0.0, "not moved"),
             ("city", 0.2, "also moved")]
    return {"treatment": "school", "outcome": "wage", "instruments": ["distance"],
            "xlabel": "distance", "first_stage": side | {"ylabel": "school"},
            "reduced_form": side | {"ylabel": "wage"},
            "moved": [{"name": n, "r": r, "low": r - 0.05, "high": r + 0.05, "role": role}
                      for n, r, role in moved]}


def _titles(monkeypatch):
    """Collect every text on the figures drawn from now on."""
    import matplotlib.pyplot as plt
    from matplotlib.text import Text

    seen, close = [], plt.close
    monkeypatch.setattr(plt, "close", lambda fig=None: (
        seen.extend(t.get_text() for t in fig.findobj(Text)), close(fig)))
    return seen


def test_a_discontinuity_shows_the_outcome_first_and_then_the_treatment(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    texts = _titles(monkeypatch)
    figures, reason = render_family_figures("rdd", _rdd(), tmp_path)
    assert reason is None
    assert list(figures) == ["A jump in pay at score = 60", "How aid changes at score = 60"]
    assert list(figures) == [t for t in texts if t in figures]  # the caption is the title
    assert {"just below", "just above", "60"} <= set(texts)  # raincloud and cutoff
    for path in figures.values():
        assert (tmp_path / path).is_file() and (tmp_path / path).with_suffix(".pdf").is_file()


def test_only_usable_places_are_drawn_when_there_are_any(tmp_path):
    pytest.importorskip("matplotlib")
    good, bad = _rdd()["designs"][0], {**_rdd()["designs"][0], "where": "age = 60"}
    for status, places in (("credible", {"score = 60"}), ("inconclusive", {"age = 60"})):
        designs = [{**bad, "status": "inconclusive"}, {**good, "status": status}]
        figures, _ = render_family_figures("rdd", {"designs": designs}, tmp_path)
        assert {title.split(" at ")[1] for title in figures} == places


def test_an_outcome_that_did_not_move_is_shown_as_such(tmp_path):
    pytest.importorskip("matplotlib")
    figures, _ = render_family_figures("rdd", _rdd(moved=False), tmp_path)
    assert list(figures)[0] == "No clear change in pay at score = 60"


def test_the_instrument_is_shown_against_treatment_outcome_and_everything_else(
        tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    texts = _titles(monkeypatch)
    figures, reason = render_family_figures("iv", _iv(), tmp_path)
    assert reason is None and len(figures) == 2
    assert {"What it does to the treatment", "What it does to the outcome"} <= set(texts)
    assert "city (should not move)" in texts and "age" in texts


def test_the_plain_comparison_stands_next_to_what_the_jumps_show(tmp_path, monkeypatch):
    """Before: a raincloud of the local effects alone, so the error that DEE corrects, its whole
    point, was nowhere to be seen."""
    pytest.importorskip("matplotlib")
    texts = _titles(monkeypatch)
    n = 20  # places; the clearest are drawn one by one, the raincloud has all
    art = {"treatment": "grant", "outcome": "pay", "tau": np.linspace(0.5, 1.5, n),
           "se": np.linspace(0.1, 0.4, n), "plain": np.full(n, 2.7),
           "labels": [f"score = {i}" for i in range(n)],
           "average": {"plain": 2.7, "effect": 1.0, "low": 0.8, "high": 1.2}}
    figures, reason = render_family_figures("dee", art, tmp_path)
    assert reason is None and list(figures) == [
        "What grant does to pay: the plain comparison and its correction"]
    assert {"plain comparison", "corrected, all rows", "from the jump at one place",
            "all rows", "score = 0"} <= set(texts)
    assert "score = 19" not in texts and any("the 14 clearest are drawn" in t for t in texts)
    assert render_family_figures("dee", {"tau": [np.nan], "se": [np.nan]}, tmp_path) == (
        {}, "no figure: nothing to draw for the dee family")


def _sc(dates, moved=True):
    rng = np.random.default_rng(1)
    years, since = np.arange(1980.0, 2000.0), np.arange(-10.0, 10.0)
    mix = 50 + 0.3 * (years - 1980)
    treated = np.arange(12) < len(dates)
    return {"leads": [{
        "row": {"policy": "tax", "group": "state = A", "date": "1990", "n_treated": len(dates),
                "n_donors": 9}, "moved": moved, "headline": "A fall in packs once tax switches on",
        "outcome": "packs", "outcome_scale": "identity", "time": "year", "unit": "state",
        "effect": -6.0, "dates": np.asarray(dates, dtype=float), "times": years,
        "treated": mix - 6 * (years >= 1990), "expected": mix, "comparison": mix + 2,
        "event_time": since, "gap": -6.0 * (since >= 0),
        "placebo_gaps": rng.normal(size=(9, 20)), "reassigned_effects": rng.normal(size=9),
        "unit_effects": {"unit": [f"s{i}" for i in range(12)], "treated": treated,
                         "effect": rng.normal(size=12) - 6.0 * treated}}]}


def test_the_treated_unit_is_drawn_against_its_mix_and_among_the_pretended(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    texts = _titles(monkeypatch)
    figures, reason = render_family_figures("sc", _sc([1990]), tmp_path)
    assert reason is None and list(figures) == [
        "A fall in packs once tax switches on",
        "The gap in packs between the treated and their mix of others"]
    assert {"the mix that moved alike before", "this one", "treated on paper", "1990"} <= set(texts)
    # nothing is claimed where nothing was found
    figures, _ = render_family_figures("sc", _sc([1990], moved=False), tmp_path)
    assert list(figures)[0] == "No clear change in packs once tax starts"


def test_units_that_start_at_different_times_are_drawn_by_time_since_their_start(tmp_path):
    pytest.importorskip("matplotlib")
    figures, reason = render_family_figures("sc", _sc([1988, 1990, 1992]), tmp_path)
    assert reason is None and list(figures) == [
        "The gap in packs between the treated and their mix of others",
        "The gap in packs of every single state"]


def test_a_boundary_in_two_variables_gets_a_map(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    texts = _titles(monkeypatch)
    rng = np.random.default_rng(3)
    art, xy = _rdd(), rng.uniform(0, 100, (2, 600))
    scale, normal = xy.std(axis=1), np.array([0.6, 0.8])
    distance = normal @ ((xy - 50) / scale[:, None])
    t = (rng.random(600) < np.where(distance >= 0, 0.9, 0.1)).astype(float)
    art["designs"][0] |= {
        "running": ["test", "need"], "running_scale": "distance", "cutoff": 0.0,
        "running_values": np.where(np.abs(distance) < 1, distance, np.nan), "outcomes": [],
        "treatment_values": t, "treatment_lines": _lines(distance, t, 0, 1),
        "treatment_bandwidth": 1.0, "where": "test + need = 100",
        "line": {"values": xy, "normal": normal, "scale": scale, "center": np.full(2, 50.0)}}
    figures, reason = render_family_figures("rdd", art, tmp_path)
    assert reason is None and list(figures) == [
        "How aid changes at test + need = 100", "Where aid changes: test + need = 100"]
    assert {"with aid", "without aid", "test", "need", "distance to the boundary"} <= set(texts)


def test_a_slanted_boundary_is_drawn_along_the_score_that_it_is_named_after(tmp_path, monkeypatch):
    """The axis counted standard deviations without saying so, and the boundary lay at 0.06 of
    them, not at 0."""
    pytest.importorskip("matplotlib")
    texts, rng = _titles(monkeypatch), np.random.default_rng(3)
    xy, scale, normal = rng.uniform(0, 100, (2, 600)), np.array([20.0, 25.0]), np.array([0.8, 0.6])
    from_row = normal @ ((xy - 50) / scale[:, None])  # the boundary is 0.06 from this row
    score = xy[0] + 0.6 * xy[1]  # 0.6 / 25 over 0.8 / 20
    t = (from_row >= 0.06).astype(float)
    line = {"values": xy, "normal": normal, "scale": scale, "center": 50 + 0.06 * normal * scale}
    design = _rdd()["designs"][0] | {
        "running": ["test", "need"], "running_scale": "distance", "running_values": from_row,
        "cutoff": 0.06, "where": "test + 0.6 x need = 81.5, near test = 51 and need = 50.9",
        "line": line, "treatment_values": t, "treatment_lines": _lines(from_row, t, 0.06, 1),
        "treatment_bandwidth": 1.0, "outcomes": []}
    r, cutoff, cut, unit = survey_figures._across(design)
    assert (r.key, cut, unit) == ("test + 0.6 x need", "81.5", 25.0)
    assert np.allclose(r.values, score) and np.isclose(cutoff, 81.5)
    assert np.array_equal(r.values >= cutoff, t == 1)
    render_family_figures("rdd", {"designs": [design]}, tmp_path)
    assert {"test + 0.6 x need", "81.5"} <= set(texts)
    # with more columns, or when one of them decides nearly alone, no such score has a name
    for other in ({"line": None}, {"where": "test = 51, near need = 50.9"}):
        r, cutoff, cut, unit = survey_figures._across(design | other)
        assert (r.key, cutoff, cut, unit) == (survey_figures.FROM_BOUNDARY, 0.0, "boundary", 1.0)
        assert np.allclose(r.values, from_row - 0.06)


def test_two_figures_with_the_same_caption_are_both_kept(tmp_path):
    pytest.importorskip("matplotlib")
    twice = {"designs": _rdd()["designs"] * 2}
    figures, _ = render_family_figures("rdd", twice, tmp_path)
    assert len(figures) == len(set(figures.values())) == 4


def test_a_figure_that_cannot_be_drawn_is_reported_and_the_others_stay(tmp_path):
    plt = pytest.importorskip("matplotlib.pyplot")
    art = _rdd()
    art["designs"][0]["treatment_lines"] = None
    figures, reason = render_family_figures("rdd", art, tmp_path)
    assert len(figures) == 1 and reason.startswith("figure rendering failed:")
    assert plt.get_fignums() == []  # the half-drawn one does not stay open
    with pytest.raises(ValueError, match="unknown family"):
        render_family_figures("tarot", {}, tmp_path)


# ---------------------------------------------------------------------------------------
# inside a survey
# ---------------------------------------------------------------------------------------


def _bend(n=800):
    """The slope of y goes from 0.5 to 2.5 at z = 2."""
    rng = np.random.default_rng(0)
    z = rng.uniform(0, 4, n)
    return pd.DataFrame({"z": z, "y": 1 + 0.5 * z + 2 * np.clip(z - 2, 0, None)
                         + rng.normal(0, 0.3, n)})


def _survey(tmp_path, **kwargs):
    return survey(_bend(), rng=np.random.default_rng(0), out_dir=tmp_path, search=False, **kwargs)


def test_every_family_that_ran_has_figures_and_the_others_say_why_not(tmp_path):
    pytest.importorskip("matplotlib")
    out = _survey(tmp_path, cutoffs={"z": [1.0, 2.0]}, thresholds={"z": [1.0, 2.0]})
    for name in ("kink", "bunching"):
        fam = out.families[name]
        assert fam.no_figure_reason is None, fam.no_figure_reason
        assert len(fam.figures) == len(set(fam.figures.values())) == 2  # one per cutoff
        for caption, path in fam.figures.items():
            assert " = " in caption and path.startswith(f"figures/{name}_")
            assert name == "kink" or caption.startswith("No clear pile of rows at z = ")
            assert (tmp_path / path).is_file()
    for fam in out.families.values():
        if fam.status in ("skipped", "needs_input"):
            assert fam.figures == {} and fam.no_figure_reason.startswith("no figure:")


def test_without_matplotlib_the_survey_completes_and_says_what_is_missing(tmp_path, monkeypatch):
    real = importlib.util.find_spec
    monkeypatch.setattr(survey_figures, "find_spec",
                        lambda name, *a: None if name == "matplotlib" else real(name, *a))
    kink = _survey(tmp_path, cutoffs={"z": 2.0}).families["kink"]
    assert kink.status == "credible" and kink.figures == {}
    assert kink.no_figure_reason == survey_figures.NO_MPL_REASON
    assert 'pip install "natex-discovery[plot]"' in survey_figures.NO_MPL_REASON


def test_a_broken_figure_never_changes_a_verdict(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")

    def broken(art, folder):
        raise ValueError("cannot draw this")
        yield

    monkeypatch.setitem(survey_figures._DRAW, "kink", broken)
    kink = _survey(tmp_path, cutoffs={"z": 2.0}).families["kink"]
    assert kink.status == "credible" and kink.figures == {}
    assert "cannot draw this" in kink.no_figure_reason
