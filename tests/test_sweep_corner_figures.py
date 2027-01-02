"""A corner is drawn beside the rows that its rule does not concern, a cutoff that differs between
groups with the change in every group."""

import numpy as np
import pytest
from test_sweep_corners import _healthy, _later_income, _sweep

plt = pytest.importorskip("matplotlib.pyplot", reason="needs natex-discovery[plot]")

from matplotlib.colors import to_hex  # noqa: E402

from natex.report.style import INK, MUTED, SIDES, SOFT_INK  # noqa: E402
from natex.sweep import figures  # noqa: E402


@pytest.fixture
def drawn(monkeypatch):
    """The figure of a finding, still open."""
    kept = []
    monkeypatch.setattr(figures, "store", lambda fig, *a: kept.append(fig))
    monkeypatch.setattr(plt, "close", lambda *a: None)

    def draw(table, f, which="lead"):
        getattr(figures, f"{which}_figure")(table, f, "unused")
        kept[-1].canvas.draw()
        return kept[-1]

    return draw


@pytest.fixture(scope="module")
def helped():
    return _sweep(_healthy(), targets=["health"])


@pytest.fixture(scope="module")
def pupils():
    return _sweep(_later_income(), targets=["later income"])


def _titles(fig):
    return [ax.get_title(loc="left") for ax in fig.axes]


def _apart(texts, fig):
    """No two texts lie on each other."""
    boxes = [t.get_window_extent(fig.canvas.get_renderer()) for t in texts if t.get_text()]
    return not any(a.overlaps(b) for i, a in enumerate(boxes) for b in boxes[:i])


def test_a_corner_stands_beside_the_others_on_one_scale(helped, drawn):
    f = helped.findings[0]
    fig = drawn(helped.table, f)
    ax, side, beside = fig.axes
    assert ax.get_title(loc="left") == "Income up to 20,000"
    assert beside.get_title(loc="left") == "Income above 20,000"
    assert ax.get_ylim() == beside.get_ylim() == side.get_ylim()
    assert ax.get_xlim() == beside.get_xlim()
    assert ax.get_xlabel() == beside.get_xlabel() == "age"
    assert [t.get_text() for a in (ax, beside) for t in a.texts] == ["65", "65"]
    # the others are drawn at the same place, and as two lines: a jump of theirs would show
    grey = [ln for ln in beside.lines if to_hex(ln.get_color()) == SOFT_INK.lower()
            and len(ln.get_xdata()) > 2]
    left, right = sorted(grey, key=lambda ln: min(ln.get_xdata()))
    assert max(left.get_xdata()) < 65 <= min(right.get_xdata())
    seen = {to_hex(c).upper() for dots in beside.collections for c in dots.get_facecolors()}
    assert seen == {MUTED.upper()}
    colours = {to_hex(ln.get_color()).upper() for ln in ax.lines}
    assert colours >= set(SIDES)


def test_the_names_of_the_panels_are_ink_and_touch_nothing(helped, drawn):
    fig = drawn(helped.table, helped.findings[0])
    ax, side, beside = fig.axes
    names = [a._left_title for a in fig.axes]
    assert {to_hex(t.get_color()) for t in names} <= {INK, SOFT_INK}
    assert _apart([*fig.texts, *names, *ax.texts, *beside.texts], fig)
    ticks = [t for a in (ax, beside) for t in a.get_xticklabels()]
    assert _apart(ticks, fig)
    note = next(t.get_text() for t in fig.texts if "Regression" in t.get_text())
    assert f"{(_healthy().income <= 20000).sum():,} rows with income up to 20,000" in note


def test_a_cutoff_of_each_school_has_no_number(pupils, drawn):
    f = pupils.findings[0]
    fig = drawn(pupils.table, f)
    ax = fig.axes[0]
    assert [t.get_text() for t in ax.texts] == ["score cutoff of each school"]
    assert ax.get_xlabel() == "score minus the cutoff of its school"


def test_the_change_is_shown_for_every_school(pupils, drawn):
    f = pupils.findings[0]
    fig = drawn(pupils.table, f, "support")
    assert _titles(fig) == ["Same estimate at 40 other cutoffs", "With other window widths",
                            "For each school"]
    ax = fig.axes[-1]
    names = [t.get_text() for t in ax.get_yticklabels()]
    assert names == ["C", "B", "A"]  # from the bottom to the top
    each = {name: (size, error) for name, size, error, _ in f.evidence["groups"]}
    lines = [ln for ln in ax.lines if len(ln.get_xdata()) == 2
             and to_hex(ln.get_color()).upper() == MUTED.upper()]
    for ln, name in zip(lines, names):
        size, error = each[name]
        assert np.allclose(ln.get_xdata(), [size - 1.96 * error, size + 1.96 * error])
    assert _apart([a._left_title for a in fig.axes], fig)
    assert _apart(ax.get_yticklabels(), fig)


def test_the_numbers_under_three_panels_do_not_touch(drawn):
    """Three panels share the width of two, and factors such as \u00d71.04 are long."""
    df = _later_income()
    df["later income"] = np.exp(df["later income"] / 10)
    out = _sweep(df, targets=["later income"])
    fig = drawn(out.table, out.findings[0], "support")
    for ax in fig.axes:
        lo, hi = ax.get_xlim()
        shown = [t for q, t in zip(ax.get_xticks(), ax.get_xticklabels()) if lo <= q <= hi]
        assert all(t.get_text().startswith("\u00d7") for t in shown)
        assert len(shown) >= 2 and _apart(shown, fig)


def test_of_many_groups_with_long_names_the_largest_are_shown(pupils, drawn):
    f = pupils.findings[0]
    many = [(f"Primary school number {i} of the north", 4.0 + i / 10, 1.0, 40 + i)
            for i in range(30)]
    old = f.evidence["groups"]
    f.evidence["groups"] = many
    try:
        fig = drawn(pupils.table, f, "support")
    finally:
        f.evidence["groups"] = old
    ax = fig.axes[-1]
    names = [t.get_text() for t in ax.get_yticklabels()]
    assert len(names) == 12 and all("\u2026" in q for q in names)
    assert ax.get_title(loc="left") == "In the 12 largest groups"
    box = fig.axes[-2].get_window_extent()
    assert all(t.get_window_extent().x0 > box.x1 for t in ax.get_yticklabels())
