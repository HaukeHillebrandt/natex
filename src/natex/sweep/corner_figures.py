"""How findings at cutoffs that need two columns are drawn.

``beside_the_others``  a break that only the rows on one side of a limit have: next to them, on
                       the same scale, what the rows on the other side do at the same place
``group_panel``        all schools are compared at their own cutoffs: the change in each of them
"""

from __future__ import annotations

import numpy as np

from natex.report.raincloud import thin
from natex.report.style import AXIS, INK, MUTED, SOFT_INK, VERMILLION, cut_line, dots
from natex.sweep.breaks import bin_series
from natex.sweep.columns import ColumnTable, Variable
from natex.sweep.corners import Made
from natex.sweep.cuts import other_side
from natex.words import capitalized

MOST_GROUPS = 12  # groups with a line of their own in the support figure


def cut_label(r: Variable, words: str) -> str:
    """The name of the cutoff over the plot. Where every school has its own there is no number."""
    if not isinstance(r, Made) or not r.where:
        return words
    if r.own and " of each " not in r.where:
        return f"{r.of[0]} {r.what}"
    return r.where.removeprefix("at the ").removeprefix("where ")


def axis_words(r: Made) -> str:
    """What a running variable measures that was made of two columns."""
    if not r.own:
        return r.key
    how = "divided by" if r.transform == "log10" else "minus"
    return f"{r.of[0]} {how} the {r.what} {'of' if ' of each ' in r.where else 'for'} its {r.by}"


def beside_the_others(fig, ax, side, table: ColumnTable, f, others) -> None:
    """Make room next to ``ax``, which shows the rows of the group, for x and y of the ``others``:
    averages, and a grey line that starts anew at the cutoff. A jump of theirs would show as well.
    ``side`` keeps its place, and all panels have one scale."""
    from natex.sweep.figures import _smooth, cut_place, format_axis, limits

    g, t = table[f.test.group], f.test
    r, v = table[t.running], f.evidence["values"]
    x, y = others
    ok = np.isfinite(x) & np.isfinite(y)
    box, gap = ax.get_position(), 0.03
    top = box.y1 - 0.055  # the names of the panels need a line of their own
    wide = (box.width - gap) / 2
    ax.set_position([box.x0, box.y0, wide, top - box.y0])
    side.set_position([side.get_position().x0, box.y0, side.get_position().width, top - box.y0])
    beside = fig.add_axes([box.x0 + wide + gap, box.y0, wide, top - box.y0])
    share, drawn = v.kind == "binary", []
    if ok.sum() > 1:
        if not share:  # the rows themselves, as many at most as in the picture of the group
            order = np.argsort(x[ok], kind="stable")[thin(np.arange(ok.sum()), 2500).astype(int)]
            beside.scatter(x[ok][order], y[ok][order], s=7, color=MUTED, linewidths=0, zorder=2,
                           alpha=float(np.clip(9 / np.sqrt(order.size), 0.12, 0.45)))
        b = bin_series(x[ok], min(60, max(12, int(ok.sum()) // 8)), split=t.cutoff)
        mean = b.mean(y[ok])
        dots(beside, b.center, mean, MUTED, 22)
        for m in (b.start < t.cutoff, b.start >= t.cutoff):
            if m.sum() > 2:
                smooth = _smooth(b.center[m], mean[m], b.count[m])
                drawn.append(np.clip(smooth, 0, 1) if share else smooth)
                beside.plot(b.center[m], drawn[-1], color=SOFT_INK, linewidth=2, zorder=3.5)
        drawn.append(np.array(limits(mean if share else y[ok], mean, share=share)))
    ends = np.array([*ax.get_ylim(), *(q for d in drawn for q in (d.min(), d.max()))])
    for panel in (ax, beside, side) if t.kind == "jump" else (ax, beside):
        panel.set_ylim(ends.min(), ends.max())
    beside.set_xlim(ax.get_xlim())
    lo, hi = ends.min(), ends.max()
    ticks = [q for q in ax.get_yticks() if lo <= q <= hi]
    beside.set_yticks(ticks, [""] * len(ticks))
    beside.set_ylim(lo, hi)
    beside.grid(True, axis="y")
    format_axis(beside.xaxis, r, ax.get_xlabel())
    cut_line(beside, cut_place(r, t), ax.texts[0].get_text() if ax.texts else "")
    for panel, words in ((ax, g.among), (beside, other_side(table, g))):
        panel.set_title(capitalized(words), loc="left", color=INK, pad=19)
    side.set_title(side.get_title(loc="left"), loc="left", color=SOFT_INK, pad=19)
    first, last = ax.get_xlim()
    for panel in (ax, beside):  # narrow panels: fewer numbers, and none that reaches the next one
        ticks = np.asarray(panel.get_xticks())
        ticks = ticks[(ticks >= first) & (ticks <= last - 0.08 * (last - first))]
        panel.set_xticks(ticks[::2] if len(ticks) > 6 and r.transform != "log10" else ticks)
        panel.set_xlim(first, last)


def room_for_groups(f) -> tuple[int, float]:
    """(panels, height of the support figure): one more panel if groups have cutoffs of their
    own."""
    n = len(f.evidence.get("groups") or [])
    return (1, max(2.5, 1.1 + 0.24 * min(n, MOST_GROUPS))) if n > 1 else (0, 2.5)


def group_panel(axes, f, v: Variable | None, by: str) -> None:
    """In the last of three panels the change at the cutoff of every group of ``by``, with its 95%
    interval; of the largest ones if there are many."""
    from natex.sweep.figures import as_told, change_axis

    ax, each = axes[-1], f.evidence["groups"]
    for other in axes[:-1]:  # three titles share the width of two
        title, _, unit = other.get_title(loc="left").partition(": change of ")
        title = title.replace("Same estimate with other", "With other")
        other.set_title(title.replace("Two straight lines in", "In"), loc="left", color=SOFT_INK,
                        pad=16)
        if unit:
            ax.set_xlabel(f"change of {unit}", fontsize=8.5)
    shown = sorted(each, key=lambda g: -g[3])[:MOST_GROUPS]
    shown = [g for g in each if g in shown][::-1]
    to = as_told(f)[0]
    for i, (_, size, error, _) in enumerate(shown):
        ends = np.ravel(to(np.array([size - 1.96 * error, size + 1.96 * error])))
        ax.plot(ends, [i, i], color=MUTED, linewidth=2, solid_capstyle="round", zorder=2)
        dots(ax, np.ravel(to(np.array([size]))), [i], MUTED, 55)
    ax.axvline(0, color=AXIS, linewidth=1, zorder=1)
    ax.axvline(float(np.ravel(to(f.effect.estimate))[0]), color=VERMILLION, linewidth=2, zorder=1)
    names = [name if len(name) <= 18 else
             f"{name[:8].rstrip()}\u2026{name[-9:].lstrip(' .,:-')}" for name, *_ in shown]
    ax.set_yticks(range(len(shown)), names)
    if (long := 0.008 * max(len(n) for n in names) - 0.06) > 0:  # of the width of the figure
        box = ax.get_position()
        ax.set_position([box.x0 + long, box.y0, box.width - long, box.height])
    ax.set_ylim(-0.6, len(shown) - 0.4)
    ax.grid(True, axis="x")
    change_axis(ax.xaxis, v)
    for panel in axes:
        _room_for_numbers(panel)
    ax.set_title(f"In the {len(shown)} largest groups" if len(shown) < len(each) else
                 f"For each {by}" if len(by) <= 20 else "In each group",
                 loc="left", color=SOFT_INK, pad=16)


def _room_for_numbers(ax) -> None:
    """Every second number under a panel that is too narrow for all of them."""
    lo, hi = sorted(ax.get_xlim())
    ticks = np.array([q for q in ax.get_xticks() if lo <= q <= hi])
    letters = sum(len(ax.xaxis.get_major_formatter()(q, i)) + 1.5 for i, q in enumerate(ticks))
    if letters * 0.0085 > ax.get_position().width:  # the width of a letter, in that of the figure
        ax.set_xticks(ticks[::2])
        ax.set_xlim(lo, hi)


__all__ = ["axis_words", "beside_the_others", "cut_label", "group_panel", "room_for_groups"]
