"""Pictures for the methods that the search does not have, in its style.

:func:`mix_figure`     treated units, the mix of others that stands in for them, and the gap
                       among the gaps of units that were treated only on paper
:func:`gap_figure`     the gap by time since the start, with one line per pretended treatment
:func:`pile_figure`    rows counted around a threshold, and how unusual the pile is
:func:`check_figure`   the plain comparison at every place next to the effect that the jump
                       there shows
:func:`map_figure`     a boundary in two running variables

Each takes what its family left behind and computes nothing. On the right is always a
raincloud of the quantity on the left, one drop per unit, bin or place.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import numpy as np

from natex.report.raincloud import raincloud, thin
from natex.report.style import (
    AXIS,
    INK,
    MUTED,
    SIDES,
    SOFT_INK,
    STYLE,
    VERMILLION,
    FigurePaths,
    cut_line,
    dots,
    mpl,
)
from natex.sweep.figures import among_others, canvas, column, format_axis, limits, store
from natex.words import number_or_dash, tick_text

LEGEND = dict(loc="best", fontsize=8.5, frameon=True, framealpha=0.85, edgecolor="none",
              labelcolor=INK)


def _saved(plt, fig, folder: Path, stem: str) -> FigurePaths:
    try:
        return store(fig, folder, stem)
    finally:
        plt.close(fig)


# ---------------------------------------------------------------------------------------
# synthetic control
# ---------------------------------------------------------------------------------------


def _rest(lead: dict, ax) -> None:
    among_others(ax, lead["reassigned_effects"], lead["effect"], "treated on paper",
                 "The same gap for other units")


def mix_figure(lead: dict, folder: Path, stem: str) -> FigurePaths:
    """The treated units against their mix; the effect is the space between the two."""
    plt, row = mpl(), lead["row"]
    v = column(lead["outcome"], [], lead["outcome_scale"])
    when, first = np.asarray(lead["times"], dtype=float), float(np.min(lead["dates"]))
    treated, mix = (np.asarray(lead[k], dtype=float) for k in ("treated", "expected"))
    note = (f"Synthetic control · {row['n_treated']} treated, mixed from {row['n_donors']} "
            f"others · {when.size} periods")
    with plt.rc_context(STYLE):
        fig, (ax, side) = canvas(plt, lead["headline"], note)
        ax.plot(when, lead["comparison"], color=MUTED, linewidth=2, label="average of the others")
        ax.plot(when, mix, color=SIDES[0], linewidth=2, dashes=(3, 2),
                label="the mix that moved alike before")
        ax.plot(when, treated, color=VERMILLION, linewidth=2.4,
                label=textwrap.shorten(str(row["group"]), 34, placeholder=" ..."))
        dots(ax, when, treated, VERMILLION, 24)
        ax.fill_between(when, mix, treated, where=when >= first, color=VERMILLION, alpha=0.12,
                        linewidth=0)
        step = float(np.min(np.diff(when))) if when.size > 1 else 0.0
        cut_line(ax, first - 0.5 * step, str(row["date"]))
        ax.grid(axis="y")
        ax.legend(**LEGEND)
        format_axis(ax.xaxis, column(str(lead["time"]), when, "date"), str(lead["time"]))
        format_axis(ax.yaxis, v, lead["outcome"])
        _rest(lead, side)
        return _saved(plt, fig, folder, stem)


def gap_figure(lead: dict, folder: Path, stem: str, title: str) -> FigurePaths:
    """The gap to the mix by time since the start; grey lines were treated only on paper."""
    plt = mpl()
    since, gap = (np.asarray(lead[k], dtype=float) for k in ("event_time", "gap"))
    others = np.atleast_2d(np.asarray(lead["placebo_gaps"], dtype=float))
    row = lead["row"]
    note = (f"Synthetic control · {row['n_treated']} treated, mixed from {row['n_donors']} others "
            f"· {len(others) if others.size else 0} pretended treatments")
    with plt.rc_context(STYLE):
        fig, (ax, side) = canvas(plt, title, note)
        if others.size:
            ax.plot(since, others.T, color=MUTED, linewidth=0.8, alpha=0.35, zorder=1)
            ax.plot([], [], color=MUTED, linewidth=1.2, label="treated only on paper")
        ax.axhline(0, color=AXIS, linewidth=1)
        for m, color, name in ((since < 0, SIDES[0], "before"), (since >= 0, SIDES[1], "after")):
            ax.plot(since[m], gap[m], color=color, linewidth=2.4, zorder=4, label=name)
            dots(ax, since[m], gap[m], color, 26)
        cut_line(ax, -0.5, "start")
        ax.set_ylim(*limits(np.r_[others.ravel(), gap], gap))
        ax.grid(axis="y")
        ax.legend(**LEGEND)
        format_axis(ax.xaxis, None, "periods since the start")
        format_axis(ax.yaxis, None, f"{lead['outcome']}: treated minus mix"
                    + (" (log10)" if lead["outcome_scale"] == "log10" else ""))
        _rest(lead, side)
        return _saved(plt, fig, folder, stem)


# ---------------------------------------------------------------------------------------
# bunching
# ---------------------------------------------------------------------------------------


def pile_figure(item: dict, folder: Path, stem: str, title: str) -> FigurePaths:
    """Rows per bin around the threshold and the curve through the bins away from it."""
    plt = mpl()
    edges, seen, usual = (np.asarray(item[k], dtype=float)
                          for k in ("edges", "observed", "expected"))
    center, width = (edges[:-1] + edges[1:]) / 2, np.diff(edges)
    lo, hi = item["window"]
    near = (center > lo) & (center < hi)
    below = center < item["threshold"]
    note = f"Bunching · {int(seen.sum()):,} rows, {tick_text(float(width[0]))} per bin"
    with plt.rc_context(STYLE):
        fig, (ax, side) = canvas(plt, title, note)
        for m, color, name in ((~near, MUTED, "other bins"), (near & below, SIDES[0], "just below"),
                               (near & ~below, SIDES[1], "at or just above")):
            ax.bar(center[m], seen[m], width=0.84 * width[m], color=color, alpha=0.6, linewidth=0,
                   label=name)
        ax.plot(center, usual, color=INK, linewidth=1.8, dashes=(3, 2), zorder=4,
                label="expected from the other bins")
        cut_line(ax, item["threshold"], number_or_dash(item["threshold"]))
        ax.grid(axis="y")
        ax.legend(**LEGEND)
        format_axis(ax.xaxis, None, item["column"])
        format_axis(ax.yaxis, None, "number of rows")
        more = seen - usual
        raincloud(side, [more[~near], more[near & below], more[near & ~below]],
                  labels=("other\nbins", "just\nbelow", "at or\nabove"), colors=[MUTED, *SIDES])
        side.axhline(0, color=AXIS, linewidth=1)
        side.set_title("Rows more than expected, per bin", loc="left", color=SOFT_INK)
        format_axis(side.yaxis, None, "")
        return _saved(plt, fig, folder, stem)


# ---------------------------------------------------------------------------------------
# the check of the plain comparison
# ---------------------------------------------------------------------------------------


def check_figure(art: dict, folder: Path, stem: str, title: str, most: int = 14) -> FigurePaths:
    """Grey: rows with and without treatment compared; colour: what the jump there shows."""
    plt = mpl()
    tau, se, plain = (np.asarray(art[k], dtype=float) for k in ("tau", "se", "plain"))
    a = art["average"]
    shown = np.sort(np.argsort(se, kind="stable")[:most])  # the clearest places
    shown = shown[np.argsort(-tau[shown], kind="stable")]
    few = "" if shown.size == tau.size else f", the {shown.size} clearest are drawn"
    note = (f"Check of the plain comparison · {tau.size} places at which {art['treatment']} "
            f"jumps{few}")
    y = np.arange(shown.size, 0, -1)
    with plt.rc_context(STYLE):
        fig, (ax, side) = canvas(plt, title, note, ratios=(1.9, 1.0))
        fig.subplots_adjust(left=0.24)
        ax.axvline(0, color=AXIS, linewidth=1)
        ax.hlines(y, tau[shown] - 1.96 * se[shown], tau[shown] + 1.96 * se[shown],
                  color=SIDES[0], linewidth=1.6, alpha=0.7)
        dots(ax, plain[shown], y, MUTED, 46)
        dots(ax, tau[shown], y, SIDES[0], 46)
        ax.plot([a["low"], a["high"]], [0, 0], color=VERMILLION, linewidth=2.6)
        ax.scatter([a["plain"]], [0], marker="D", s=62, color=MUTED, edgecolors="white", zorder=4,
                   label="plain comparison")
        ax.scatter([a["effect"]], [0], marker="D", s=62, color=VERMILLION, edgecolors="white",
                   zorder=4, label="corrected, all rows")
        ax.scatter([], [], s=46, color=SIDES[0], label="from the jump at one place")
        ax.set_yticks([*y, 0], [*(textwrap.shorten(art["labels"][i], 32, placeholder=" ...")
                                  for i in shown), "all rows"])
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.8, shown.size + 0.8)
        ax.set_xlim(*limits(np.r_[tau[shown], plain[shown]], [a["low"], a["high"], 0.0],
                            tau[shown] - se[shown], tau[shown] + se[shown]))
        ax.grid(axis="x")
        ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 0.985), ncols=3, columnspacing=1.2,
                  handletextpad=0.3)
        format_axis(ax.xaxis, None, f"difference in {art['outcome']} with {art['treatment']}")
        raincloud(side, [plain, tau], labels=("plain\ncomparison", "from the\njump"),
                  colors=[MUTED, SIDES[0]])
        side.axhline(0, color=AXIS, linewidth=1)
        side.set_title("All places", loc="left", color=SOFT_INK)
        format_axis(side.yaxis, None, "")
        return _saved(plt, fig, folder, stem)


# ---------------------------------------------------------------------------------------
# a boundary in two running variables
# ---------------------------------------------------------------------------------------


def map_figure(design: dict, folder: Path, stem: str, title: str) -> FigurePaths:
    """Every row at its two running values, coloured by treatment, and the boundary."""
    plt = mpl()
    t = np.asarray(design["treatment_values"], dtype=float)
    line = design["line"]
    x, y = (np.asarray(v, dtype=float) for v in line["values"])
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(t)
    near = ok & np.isfinite(np.asarray(design["running_values"], dtype=float))
    names = design["running"]
    note = (f"Regression discontinuity · {int(ok.sum()):,} rows · share with "
            f"{design['treatment']} by distance to the boundary on the right")
    level = np.nanmedian(t[ok])
    treated = t > level if set(np.unique(t[ok])) - {0.0, 1.0} else t == 1
    with plt.rc_context(STYLE):
        fig, (ax, side) = canvas(plt, title, note, ratios=(1.7, 1.0))
        drawn = thin(np.flatnonzero(ok), 3000).astype(int)
        fade = float(np.clip(14 / np.sqrt(drawn.size), 0.3, 0.85))
        for m, color, name in ((~treated, SIDES[0], f"without {design['treatment']}"),
                               (treated, SIDES[1], f"with {design['treatment']}")):
            at = drawn[m[drawn]]
            ax.scatter(x[at], y[at], s=13, color=color, alpha=fade, linewidths=0, label=name)
        # points on the boundary: normal · (row - center) / scale = 0
        (a, b), (cx, cy) = np.asarray(line["normal"]) / np.asarray(line["scale"]), line["center"]
        box = [np.quantile(v[near], [0.0, 1.0]) for v in (x, y)]
        if abs(b) * np.ptp(y[ok]) >= abs(a) * np.ptp(x[ok]):
            px = np.linspace(*box[0], 50)
            py = cy - a / b * (px - cx)
        else:
            py = np.linspace(*box[1], 50)
            px = cx - b / a * (py - cy)
        inside = (px >= box[0][0]) & (px <= box[0][1]) & (py >= box[1][0]) & (py <= box[1][1])
        ax.plot(px[inside], py[inside], color=INK, linewidth=2.2, dashes=(4, 2), zorder=5,
                label="boundary")
        ax.set_xlim(*limits(x[ok]))
        ax.set_ylim(*limits(y[ok]))
        legend = ax.legend(**LEGEND)
        for handle in legend.legend_handles[:2]:
            handle.set(alpha=1.0, sizes=[30])
        format_axis(ax.xaxis, None, names[0])
        format_axis(ax.yaxis, None, names[1])
        v = column(design["treatment"], t)
        s = np.asarray(design["running_values"], dtype=float) - design["cutoff"]
        for m, color, fit in ((near & (s < 0), SIDES[0], design["treatment_lines"][0]),
                              (near & (s >= 0), SIDES[1], design["treatment_lines"][1])):
            if not m.any():
                continue
            parts = np.array_split(np.flatnonzero(m)[np.argsort(s[m], kind="stable")],
                                   max(1, min(10, int(m.sum()) // 12)))
            dots(side, [s[p].mean() for p in parts], [t[p].mean() for p in parts], color)
            u = np.linspace(s[m].min(), s[m].max(), 20)
            u = u[np.abs(u) <= design["treatment_bandwidth"]]
            side.plot(u, fit[0] + fit[1] * u, color=color, linewidth=2.4)
        cut_line(side, 0.0, "boundary")
        side.grid(axis="y")
        format_axis(side.yaxis, v, "")
        format_axis(side.xaxis, None, "distance to the boundary")
        return _saved(plt, fig, folder, stem)


__all__ = ["check_figure", "gap_figure", "map_figure", "mix_figure", "pile_figure"]
