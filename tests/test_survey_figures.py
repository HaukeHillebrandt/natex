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


def test_local_effects_are_a_raincloud(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    texts = _titles(monkeypatch)
    figures, reason = render_family_figures(
        "dee", {"tau": [2.0, 1.5, np.nan, 2.5], "se": [0.1] * 4}, tmp_path)
    assert reason is None and len(figures) == 1 and "no effect" in texts
    assert render_family_figures("dee", {"tau": [np.nan], "se": [np.nan]}, tmp_path) == (
        {}, "no figure: nothing to draw for the dee family")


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
