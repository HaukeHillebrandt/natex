"""Every design has a lead figure that shows the break, drawn from the finding's own numbers."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from natex.sweep.findings import cut_place
from natex.sweep.runner import sweep

pytest.importorskip("matplotlib", reason="needs natex-discovery[plot]")

from natex.sweep import figures  # noqa: E402
from natex.sweep.columns import Variable  # noqa: E402
from natex.sweep.figures import (  # noqa: E402
    _draw_break,
    change_axis,
    column,
    lead_figure,
    support_figure,
)


def _table(which: str) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 1200
    if which in ("rd", "rd kink", "rd share"):
        x = rng.uniform(0, 100, n)
        y = {"rd": 0.1 * x + 6 * (x >= 60) + rng.normal(0, 3, n),
             "rd kink": 2 * np.clip(x - 60, 0, None) + rng.normal(0, 4, n),
             "rd share": (rng.random(n) < 0.15 + 0.6 * (x >= 60)).astype(int)}[which]
        return pd.DataFrame({"score": x, "outcome": y})
    if which == "its":
        t = np.arange(120)
        return pd.DataFrame({"month": pd.date_range("2015-01-01", periods=120, freq="MS"),
                             "outcome": 200 + 0.8 * t - 45 * (t >= 66) + rng.normal(0, 9, 120)})
    if which == "did":
        day, g = rng.integers(0, 3650, 2 * n), rng.choice(list("ABCD"), 2 * n)
        return pd.DataFrame({
            "date": pd.to_datetime("2010-01-01") + pd.to_timedelta(day, "D"), "region": g,
            "outcome": 0.002 * day + 6 * ((g == "C") & (day >= 2000)) + rng.normal(0, 3, 2 * n)})
    if which == "policy":
        rows = [(f"d{i}", 2000 + t, int(i < 6 and t >= 8), i % 5 + 0.3 * t
                 + 5 * (i < 6 and t >= 8) + rng.normal()) for i in range(24) for t in range(16)]
        return pd.DataFrame(rows, columns=["district", "year", "ban", "outcome"])
    if which == "arrivals":
        m = np.repeat(pd.date_range("2016-01-01", periods=80, freq="MS"),
                      rng.poisson(np.where(np.arange(80) < 45, 12, 34)))
        return pd.DataFrame({"filed": m + pd.to_timedelta(rng.integers(0, 28, m.size), "D"),
                             "outcome": rng.normal(size=m.size)})
    if which.endswith("spell"):  # a level that returns: of all rows, of one region, of their number
        day = rng.integers(0, 2922, 2 * n)
        day = np.r_[day, rng.integers(1500, 1680, 300 * (which == "arrivals spell"))]
        g = rng.choice(list("ABCD"), day.size)
        on = (day >= 1500) & (day < 1680) & ((g == "C") | (which != "did spell"))
        return pd.DataFrame({
            "date": pd.to_datetime("2012-01-01") + pd.to_timedelta(day, "D"), "region": g,
            "outcome": 5 * on * (which != "arrivals spell") + rng.normal(0, 3, day.size)})
    x = rng.uniform(0, 100, 5000)
    move = (x > 50) & (x < 62) & (rng.random(5000) < 0.7)
    x[move] = rng.uniform(44, 50, move.sum()) if which == "density" else 50
    return pd.DataFrame({"turnover": x, "outcome": rng.normal(size=5000)})


CASES = {"rd": "rd", "rd kink": "rd", "rd share": "rd", "its": "its", "did": "did",
         "policy": "policy", "arrivals": "arrivals", "density": "density", "pile": "density",
         "its spell": "its", "did spell": "did", "arrivals spell": "arrivals"}


@pytest.fixture(scope="module", params=list(CASES))
def drawn(request, tmp_path_factory):
    """(finding, table, main axes, side axes) with the canvas kept open."""
    import matplotlib.pyplot as plt

    out = sweep(_table(request.param), rng=np.random.default_rng(1), replicas=99,
                designs=[CASES[request.param]], rows="cases")
    f = out.findings[0]
    kept = {}
    real, figures.store = figures.store, lambda fig, *a: kept.setdefault("fig", fig)
    try:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(plt, "close", lambda *a: None)
            lead_figure(out.table, f, tmp_path_factory.mktemp("x"))
    finally:
        figures.store = real
    yield request.param, f, out, kept["fig"].axes
    plt.close("all")


def test_the_headline_and_the_cutoff_are_on_the_figure(drawn):
    _, f, _, (ax, _) = drawn
    words = [t.get_text().replace("\n", " ") for t in ax.figure.texts]
    assert f.headline in words and any("cases" in w or "units" in w for w in words)
    assert ax.texts and ax.texts[0].get_text()
    assert ax.get_xlabel() and ax.get_ylabel()


def test_the_time_of_a_temporary_change_is_shaded_and_a_line_says_what_was_to_be_expected(drawn):
    which, f, _, (ax, side) = drawn
    if not which.endswith("spell"):
        return
    assert f.test.kind == "spell" and f.headline.startswith("A temporary rise in ")
    first, last = (f.headline.split(" from ")[1].split(",")[0].split(" to "))
    assert ax.texts[0].get_text() == f"{first} to {last}"  # above the shaded time
    names = [t.get_text() for t in ax.get_legend().get_texts()]
    assert any(n == "what the time before and after implies" or n.endswith(
        ", if parallel to the others") for n in names)
    assert [t.get_text() for t in side.get_xticklabels()] == ["before\nand after", "during it"]


def test_nothing_is_cut_off(drawn):
    _, _, _, axes = drawn
    for a in axes:
        lo, hi = a.get_ylim()
        for line in a.lines:
            if line.get_transform() != a.transData:
                continue  # the cutoff line spans the axes by construction
            y = np.asarray(line.get_ydata(), dtype=float)
            y = y[np.isfinite(y)]
            assert lo - 1e-9 <= y.min() and y.max() <= hi + 1e-9


def test_the_side_panel_is_a_raincloud(drawn):
    _, f, _, (_, side) = drawn
    rain = sum(len(c.get_offsets()) for c in side.collections if len(c.get_offsets()) > 1)
    assert rain >= 5
    assert [t.get_text() for t in side.get_xticklabels() if t.get_text()]


def test_files_are_written_and_the_support_figure_shows_the_placebos(tmp_path):
    out = sweep(_table("rd"), rng=np.random.default_rng(1), replicas=99, designs=["rd"])
    f = out.findings[0]
    lead, support = lead_figure(out.table, f, tmp_path), support_figure(out.table, f, tmp_path)
    assert lead.png.stat().st_size > 10_000 and lead.pdf.exists()
    assert support.png.exists() and support.png != lead.png
    f.evidence.update(placebo=np.zeros(0), widths={})
    assert support_figure(out.table, f, tmp_path) is None


@pytest.mark.parametrize("scale, kind, limits, unit, shown", [
    ("log10", "numeric", (-1.8, 0.4), ", as a factor", ["×0.03", "×0.1", "×0.3", "×1"]),
    ("log10", "numeric", (-0.05, 0.3), ", as a factor", ["×1", "×1.2", "×1.4", "×1.6", "×1.8"]),
    ("flag", "binary", (-0.35, 0.05), ", in points", ["−30", "−20", "−10", "0"]),
    ("identity", "numeric", (-3, 7), "", ["−2", "0", "2", "4", "6"]),
])
def test_differences_are_shown_in_a_unit_that_can_be_read(scale, kind, limits, unit, shown):
    """Before: a fall to 3% was drawn as a gap of -1.5, the change of the logarithm."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    try:
        ax.set_ylim(*limits)
        if kind == "binary":
            ax.set_yticks([-0.3, -0.2, -0.1, 0.0])
        assert change_axis(ax.yaxis, Variable("y", "y", kind, np.ones(3), scale)) == unit
        fig.canvas.draw()
        assert [t.get_text() for t in ax.get_yticklabels() if limits[0] <= t.get_position()[1]
                <= limits[1]] == shown
    finally:
        plt.close(fig)


def test_the_line_is_drawn_at_the_number_that_names_it():
    """The legal drinking age of 21 was drawn at 21.04, the age of the first row above it."""
    age = np.linspace(19.04, 22.96, 48)
    first = age[age >= 21][0]
    df = pd.DataFrame({"age": age, "deaths": 90 + 9 * (age >= 21) - 2 * (age - 19)
                       + np.random.default_rng(0).normal(0, 1, 48)})
    out = sweep(df, rng=np.random.default_rng(0), replicas=99, at=[("age", 21, "legal age")])
    f = out.findings[0]
    assert f.test.cutoff == pytest.approx(first) and first > 21
    assert cut_place(out.table["age"], f.test) == 21
    # with rows in between the line stays where the two sides meet
    assert cut_place(out.table["age"], replace(f.test, gap=(21.02, first))) == first


def test_without_a_line_the_rows_next_to_the_cutoff_are_compared():
    """Two values above a cutoff show no line. The panel beside the chart was empty then."""
    age = np.repeat(np.arange(50.0, 67.0), 20)
    none = ((np.nan, np.nan), (np.nan, np.nan))
    fig, (_, side) = _draw_break(
        figures.mpl(), column("age", age), column("insured", (age >= 65) * 1.0), cutoff=65.0,
        width=3.0, lines=none, title="", method="", cut="65", rows="rows")
    dots = np.vstack([np.ma.filled(c.get_offsets(), np.nan) for c in side.collections
                      if len(c.get_offsets())])
    assert side.get_title(loc="left") == "The rows next to the cutoff"
    assert set(dots[:, 1]) == {0.0, 1.0}
