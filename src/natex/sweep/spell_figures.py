"""The picture of a change that lasts only for a while (:mod:`natex.sweep.spells`).

Left: the course, the time of the change shaded, and as a dashed line what the time before and
after it implies. Right: a raincloud of the values during it and around it.
"""

from __future__ import annotations

import textwrap
from collections.abc import Iterable

import numpy as np

from natex.report.raincloud import raincloud
from natex.report.style import AXIS, INK, MUTED, SIDES, SOFT_INK, above_the_plot, dots
from natex.sweep.columns import ColumnTable, Variable
from natex.sweep.figures import (
    _design,
    _measured,
    _rows_to_count,
    _smooth,
    canvas,
    change_axis,
    format_axis,
    limits,
    same_scale,
    value_axis,
)
from natex.sweep.findings import Finding, logs_of, step_name, who
from natex.sweep.spell_findings import when
from natex.sweep.spells import Course, SpellSize
from natex.words import capitalized

SIDE_BY_SIDE = ("before\nand after", "during it")
IMPLIED = "what the time before and after implies"


def draw(plt, table: ColumnTable, f: Finding):
    """The lead figure of a spell: of all rows, of one group, or of the number of rows."""
    return {"did": _of_a_group, "arrivals": _of_counts}.get(f.test.design, _of_all)(plt, table, f)


def left_out(ax, stretches: Iterable[tuple[float, float]]) -> None:
    """The time that an answer leaves out, in grey and with its name: no dot is missing there by
    mistake."""
    for first, end in stretches:
        ax.axvspan(first, end, color=MUTED, alpha=0.15, linewidth=0, zorder=0)
        ax.annotate("left out", ((first + end) / 2, 0.02), xycoords=("data", "axes fraction"),
                    rotation=90, ha="center", va="bottom", color=SOFT_INK, fontsize=8)


def _line(c: Course, s: SpellSize, x: np.ndarray) -> np.ndarray:
    """What the course before and after the spell implies at ``x``."""
    return s.line[0] + s.line[1] * (x - c.at[c.inside][0])


def _shaded(ax, r: Variable, f: Finding, c: Course) -> None:
    """The time of the spell, with its name above the plot. A single period is as wide as its
    own part of the axis, and not wider."""
    step = float(np.median(np.diff(c.at))) if c.at.size > 1 else 1.0
    own = c.at[c.inside]
    lo, hi = own[0] - step / 2, own[-1] + step / 2
    ax.axvspan(lo, hi, color=SIDES[1], alpha=0.1, linewidth=0, zorder=0)
    words = when(r, f.test).removeprefix("from ").removeprefix("in ").removeprefix("on ")
    above_the_plot(ax, (lo + hi) / 2, words)


def _near(c: Course, s: SpellSize) -> np.ndarray:
    return c.distance <= s.width


def _implied(ax, x: np.ndarray, y: np.ndarray, label: str = IMPLIED) -> None:
    ax.plot(x, y, color=INK, linewidth=1.8, dashes=(3, 2), zorder=4, label=label)


def _legend(ax) -> None:
    ax.grid(True, axis="y")
    ax.legend(loc="best", fontsize=8.5, frameon=True, framealpha=0.85, edgecolor="none",
              labelcolor=INK)


def _level(ax, c: Course, y: np.ndarray, label: str) -> None:
    """The level during the spell, as a line as long as the spell."""
    x = c.at[c.inside]
    if x.size > 1:
        ax.plot(x, y, color=SIDES[1], linewidth=2.4, zorder=4, solid_capstyle="round", label=label)


def _of_all(plt, table: ColumnTable, f: Finding):
    t, c, s, v = f.test, f.evidence["course"], f.evidence["size"], f.evidence["values"]
    r, share = table[t.running], v.kind == "binary"
    ok = np.isfinite(r.values) & np.isfinite(v.values)
    x, y, rows = r.values[ok], v.values[ok], table.rows_are
    what = f"every dot is one of the {rows}" if np.all(c.weight == 1) else (
        f"dots are averages of {rows}")
    fig, (ax, side) = canvas(plt, f.headline, textwrap.shorten(
        f"{_design(f)} · {x.size:,} {rows} · {what}", 130, placeholder=" ..."))
    _shaded(ax, r, f, c)
    near = _near(c, s)
    for m, color, size in ((~near, MUTED, 22), (near & ~c.inside, SIDES[0], 30),
                           (c.inside, SIDES[1], 34)):
        dots(ax, c.at[m], c.y[m], color, size)
    at = c.at[near]
    there = _line(c, s, c.at[c.inside]) + s.estimate
    _implied(ax, at, _line(c, s, at))
    _level(ax, c, there, "the average during it")
    ax.set_ylim(*limits(c.y, c.y, _line(c, s, at), there, share=share))
    _legend(ax)
    format_axis(ax.xaxis, r, r.key)
    value_axis(ax.yaxis, v, rows)
    # every value is moved along the dashed line to the middle of the spell
    middle = float(np.average(c.at[c.inside], weights=c.weight[c.inside]))
    if share:
        px, py, inside, close = c.at, c.y, c.inside, near
    else:
        px, py, inside = x, y, (x >= t.cutoff) & (x < t.end)
        close = (x >= c.at[near].min()) & (x <= c.at[near].max())
    moved = py - s.line[1] * (px - middle)
    level = float(_line(c, s, np.array([middle]))[0])
    raincloud(side, [moved[close & ~inside], moved[inside]], labels=SIDE_BY_SIDE,
              marks=[level, level + s.estimate], bounds=(0, 1) if share else (-np.inf, np.inf))
    format_axis(side.yaxis, v, "", logs_of(v))
    side.set_title("Moved to that time along the line", loc="left", color=SOFT_INK)
    side.set_xlabel(f"one dot per {'period' if share else 'value'}")
    return fig


def _of_a_group(plt, table: ColumnTable, f: Finding):
    t, c, s, v = f.test, f.evidence["course"], f.evidence["size"], f.evidence["values"]
    r, g, q, rows = table[t.running], table[t.group], f.evidence["series"], table.rows_are
    note = (f"{_design(f)} · {int(q.n_treated.sum()):,} {rows} with {g.key}, "
            f"{int(q.n_control.sum()):,} others")
    fig, (ax, side) = canvas(plt, f.headline, textwrap.shorten(note, 120, placeholder=" ..."))
    _shaded(ax, r, f, c)
    near, smooth = _near(c, s), _smooth(q.center, q.control, q.n_control)
    expected = smooth + _line(c, s, q.center)
    there = (expected + s.estimate)[c.inside]
    if v.kind == "binary":
        expected, there = np.clip(expected, 0, 1), np.clip(there, 0, 1)
    dots(ax, q.center, q.control, MUTED, 18)
    ax.plot(q.center, smooth, color=MUTED, linewidth=2, zorder=4, label="all others")
    for m, color, label in ((~c.inside, SIDES[0], f"{who(g)}, before and after"),
                            (c.inside, SIDES[1], f"{who(g)}, during it")):
        dots(ax, q.center[m], q.treated[m], color, 30)
        ax.scatter([], [], s=30, color=color, edgecolors="white", label=label)
    _implied(ax, q.center[near], expected[near], f"{who(g)}, if parallel to the others")
    _level(ax, c, there, "_")
    ax.set_ylim(*limits(np.r_[q.treated, q.control], q.treated[c.inside], expected[near], there,
                        share=v.kind == "binary"))
    _legend(ax)
    format_axis(ax.xaxis, r, r.key)
    value_axis(ax.yaxis, v, rows)
    first = c.at[c.inside][0]
    flat = c.y - s.line[1] * (c.at - first)  # the drift that was there anyway is taken out
    raincloud(side, [flat[near & ~c.inside], flat[c.inside]], labels=SIDE_BY_SIDE,
              marks=[s.line[0], s.line[0] + s.estimate])
    side.axhline(0, color=AXIS, linewidth=1)
    unit = change_axis(side.yaxis, v)
    side.set_title(f"Gap to the others{unit}", loc="left", color=SOFT_INK)
    side.set_xlabel("one dot per period")
    return fig


def _of_counts(plt, table: ColumnTable, f: Finding):
    t, c, s = f.test, f.evidence["course"], f.evidence["size"]
    r, edges = table[t.running], f.evidence["edges"]
    width = np.diff(edges)[np.isfinite(f.evidence["counts"])]  # of the periods in the course
    n, step = _rows_to_count(c.y), step_name(float(edges[1] - edges[0]), r)
    fig, (ax, side) = canvas(plt, f.headline, f"{_design(f)} · {int(round(n.sum())):,} "
                             f"{table.rows_are}, counted per {step}")
    _shaded(ax, r, f, c)
    near = _near(c, s)
    for m, color in ((~near, MUTED), (near & ~c.inside, SIDES[0]), (c.inside, SIDES[1])):
        ax.bar(c.at[m], n[m], width=0.82 * width[m], color=color, alpha=0.55, linewidth=0)
    _implied(ax, c.at[near], _rows_to_count(_line(c, s, c.at[near])))
    _legend(ax)
    format_axis(ax.xaxis, r, r.key)
    format_axis(ax.yaxis, None, _measured(f"number of {table.rows_are} per {step}",
                                          season=f.evidence["season"]))
    middle = np.array([c.at[c.inside].mean()])
    level = float(_line(c, s, middle)[0])
    raincloud(side, [n[near & ~c.inside], n[c.inside]], labels=SIDE_BY_SIDE,
              marks=[float(_rows_to_count(z)) for z in (level, level + s.estimate)],
              bounds=(0, np.inf))
    same_scale(ax, side)
    side.set_title(f"{capitalized(table.rows_are)} per {step}", loc="left", color=SOFT_INK)
    side.set_xlabel(f"one dot per {step}")
    format_axis(side.yaxis, None, "")
    return fig


__all__ = ["draw", "left_out"]
