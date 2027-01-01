"""The picture that carries a finding: the break itself, next to a raincloud.

``lead_figure``     left: binned means, the two fitted lines and the cutoff (for one group
                    of rows also what all other rows do, in grey);
                    right: raincloud of the values on both sides (jump) or of the
                    same slope change measured where nothing should happen (kink)
``support_figure``  is it unusual (the effect among its placebos) and does it
                    depend on how much data around the cutoff is used
``break_figure``    the lead figure's picture of a jump for any two variables, for
                    methods that did their own fitting (``natex survey``)

Only quantities already computed for the finding are drawn; nothing is refitted
with other settings. matplotlib is optional (``natex-discovery[plot]``).
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

from natex.data.parse import dates_to_decimal_years, decimal_year_to_date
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
    above_the_plot,
    cut_line,
    dots,
    mpl,
    save,
)
from natex.sweep.breaks import bin_series
from natex.sweep.columns import ColumnTable, Variable
from natex.sweep.corner_figures import (
    axis_words,
    beside_the_others,
    cut_label,
    group_panel,
    room_for_groups,
)
from natex.sweep.corners import Made
from natex.sweep.cuts import Cut
from natex.sweep.designs import EVERYWHERE
from natex.sweep.did import group_series
from natex.sweep.findings import (
    Finding,
    as_told,
    by_a_curve,
    called,
    cut_place,
    cut_words,
    logs_of,
    measured_again,
    name_of,
    policy_words,
    settings,
    step_name,
    who,
)
from natex.sweep.spells import SPELL
from natex.words import one_of, tick_text

DPI = 200
DESIGN_NAMES = {
    ("rd", "jump"): "Regression discontinuity", ("rd", "kink"): "Regression kink",
    ("within", "jump"): "Regression discontinuity in one group",
    ("within", "kink"): "Regression kink in one group",
    ("its", "jump"): "Interrupted time series", ("its", "kink"): "Interrupted time series",
    ("did", "jump"): "Difference-in-differences", ("did", "kink"): "Difference-in-differences",
    ("exposure", "jump"): "Difference-in-differences with an amount",
    ("exposure", "kink"): "Difference-in-differences with an amount",
    ("policy", "jump"): "Difference-in-differences with a policy switch",
    ("dose", "jump"): "Difference-in-differences with an amount",
    ("waves", "jump"): "Difference-in-differences with two periods",
    ("trial", "jump"): "Two settings compared",  # whether somebody drew lots is not known here
    ("density", "jump"): "Jump in the density", ("density", "pile"): "Bunching",
    ("arrivals", "jump"): "Interrupted count series",
    ("arrivals", "kink"): "Interrupted count series",
    ("feast", "jump"): "A feast whose date moves",
    ("its", SPELL): "Time series with a temporary change",
    ("did", SPELL): "Difference-in-differences with a temporary change",
    ("arrivals", SPELL): "Count series with a temporary change",
}


def _rows_to_count(z: np.ndarray, spread: float = 0.0) -> np.ndarray:
    """``spread``: the variance around ``z``, if it is an average of square roots."""
    return np.maximum((np.maximum(z, 0.0) ** 2 + spread) / 4 - 3 / 8, 0.0)


def _timed(f: Finding) -> bool:
    """Whether two groups are compared in two periods, and not under two settings."""
    return f.evidence.get("settings", ("before", "after")) == ("before", "after")


def _design(f: Finding) -> str:
    name = DESIGN_NAMES["its" if f.evidence.get("alone") else f.test.design, f.test.kind]
    return name if _timed(f) else name.replace("two periods", "two settings")


# ---------------------------------------------------------------------------------------
# axes in the units a reader knows
# ---------------------------------------------------------------------------------------


def format_axis(axis, v: Variable | None, label: str, base: float | None = None) -> None:
    """Readable ticks: dates, powers of ten, percent. ``base`` says that the values drawn are
    logarithms, and that the ticks should name what is behind them."""
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    lo, hi = sorted(axis.get_view_interval())
    base = 10.0 if v is not None and v.transform == "log10" else base
    if v is not None and v.kind == "binary":
        axis.set_major_formatter(FuncFormatter(lambda x, _: f"{100 * x:.0f}%"))
    elif base is not None:
        tens = np.log10(base)  # how many powers of ten one unit of the axis is
        lo, hi = tens * lo, tens * hi
        if hi - lo >= 2:
            step = max(1, int(np.ceil((hi - lo) / 7)))
            axis.set_major_locator(MaxNLocator(nbins=7, integer=True, steps=[1, 2, 5, 10]))
            ticks = np.arange(np.ceil(lo), hi + 1e-9, step)
        else:
            raw = [m * 10.0**k for k in range(int(np.floor(lo)), int(np.ceil(hi)) + 1)
                   for m in ((1, 2, 5) if hi - lo > 0.8 else (1, 1.5, 2, 3, 4, 5, 7))]
            ticks = np.log10([r for r in raw if lo <= np.log10(r) <= hi])
        if len(ticks) < 3 and hi - lo < 1:  # from 27 to 35
            raw = MaxNLocator(nbins=6).tick_values(10.0**lo, 10.0**hi)
            ticks = np.log10([r for r in raw if r > 0 and lo <= np.log10(r) <= hi])
        if len(ticks) >= 2:
            axis.set_ticks(np.asarray(ticks) / tens)
        axis.set_major_formatter(
            FuncFormatter(lambda x, _: tick_text(float(f"{10.0**(tens * x):.3g}"))))
    elif v is not None and v.transform == "date" and hi - lo < 3:
        axis.set_ticks(*_days(lo, hi))
    elif v is not None and v.kind == "time":
        axis.set_major_locator(MaxNLocator(nbins=8, integer=True))
        axis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0f}"))
    else:
        axis.set_major_formatter(FuncFormatter(lambda x, _: tick_text(x)))
    axis.set_label_text(textwrap.shorten(label, 70, placeholder=" ...") if axis.axis_name == "x"
                        else textwrap.fill(label, 46, max_lines=2, placeholder=" ..."))


def _days(lo: float, hi: float) -> tuple[np.ndarray, list[str]]:
    """Ticks and their words for less than three years: the first of every month, or of every
    third, sixth or twelfth, so that quarters and years begin at a tick. A few weeks get days."""
    start, stop = (decimal_year_to_date(x) for x in (lo, hi))
    first = pd.date_range(start.normalize().replace(day=1), stop, freq="MS")
    first = first[first >= start]
    if first.size >= 3:
        step = next(s for s in (1, 3, 6, 12) if ((first.month - 1) % s == 0).sum() <= 8)
        days = first[(first.month - 1) % step == 0]
        words = [f"{d:%b %Y}" for d in days]
    else:
        step = next(s for s in (1, 2, 5, 7, 14, 28) if (stop - start).days / s <= 6)
        days = pd.date_range(start.ceil("D"), max(stop, start.ceil("D")), freq=f"{step}D")
        words = [f"{d.day} {d:%b %Y}" for d in days]
    return dates_to_decimal_years(pd.Series(days)), words


def value_axis(axis, v: Variable, rows: str = "rows") -> None:
    """The axis on which an outcome is drawn, in the units in which the sentence tells it."""
    format_axis(axis, v, _measured(v, rows), logs_of(v))


def change_axis(axis, v: Variable | None) -> str:
    """Readable ticks for differences in ``v``, and their unit for the title: shares differ in
    points, and what is drawn on a logarithmic scale by a factor."""
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    if v is not None and v.kind == "binary":
        axis.set_major_formatter(FuncFormatter(lambda x, _: tick_text(round(100 * x, 1))))
        return ", in points"
    if logs_of(v) is None:
        axis.set_major_formatter(FuncFormatter(lambda x, _: tick_text(x)))
        return ""
    tens = np.log10(logs_of(v))
    lo, hi = (tens * q for q in sorted(axis.get_view_interval()))
    if hi - lo < 1:
        ticks = MaxNLocator(nbins=6).tick_values(10.0**lo, 10.0**hi)
    else:
        digits = (1, 2, 5) if hi - lo < 2 else (1, 3) if hi - lo < 4 else (1,)
        ticks = np.array([m * 10.0**k for k in range(int(np.floor(lo)), int(np.ceil(hi)) + 1)
                          for m in digits])
    ticks = np.log10(ticks[ticks > 0])
    axis.set_ticks(ticks[(ticks >= lo) & (ticks <= hi)] / tens)
    axis.set_major_formatter(
        FuncFormatter(lambda x, _: f"×{tick_text(float(f'{10.0**(tens * x):.3g}'))}"))
    return ", as a factor"


def _measured(v: Variable | str, rows: str = "", season: str | None = None) -> str:
    """The name on the value axis, and what was taken out of the values."""
    every = season if isinstance(v, str) else v.season
    out = {None: "", "year": ", without its season"}.get(every, f", without its {every} pattern")
    if not isinstance(v, str):
        v = name_of(v, rows) if v.base is None else f"values behind {v.key}"
    return v + out


def limits(values: np.ndarray, *must: np.ndarray, share: bool = False) -> tuple[float, float]:
    """Focus on the bulk of the data but never cut off the fitted lines (``share``: 0 to 1)."""
    v = values[np.isfinite(values)]
    lo, hi = (np.quantile(v, [0.01, 0.99]) if v.size else (0.0, 1.0))
    for m in must:
        m = np.asarray(m, dtype=float)
        m = m[np.isfinite(m)]
        if m.size:
            lo, hi = min(lo, m.min()), max(hi, m.max())
    pad = 0.06 * (hi - lo if hi > lo else 1.0)
    lo, hi = float(lo - pad), float(hi + pad)
    return (max(lo, -0.02), min(hi, 1.03)) if share else (lo, hi)


def canvas(plt, title: str, note: str, ratios=(2.55, 1.0)):
    """Two panels under a title that says what is to be seen, and a line about the data."""
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 5.0), width_ratios=ratios)
    title = textwrap.fill(title, 82)
    lines = title.count("\n") + 1
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.17, top=0.83 - 0.05 * (lines - 1),
                        wspace=0.24)
    fig.text(0.012, 0.975, title, fontsize=14, fontweight="bold", va="top", color=INK)
    fig.text(0.012, 0.915 - 0.052 * (lines - 1), note, fontsize=10, va="top", color=SOFT_INK)
    return fig, axes


def store(fig, out_dir: str | Path, stem: str) -> FigurePaths:
    return save(fig, out_dir, stem, dpi=DPI, bbox=None)


# ---------------------------------------------------------------------------------------
# lead figure
# ---------------------------------------------------------------------------------------


def lead_figure(
    table: ColumnTable, f: Finding, out_dir: str | Path, stem: str = "lead"
) -> FigurePaths:
    """The one picture that shows the effect."""
    from natex.sweep.amounts import draw_amount  # these need the axes of this file
    from natex.sweep.exposed import draw_exposure

    draw = {"did": _draw_did, "policy": _draw_policy, "dose": draw_amount, "waves": _draw_waves,
            "trial": _draw_trial, "feast": _draw_feast, "density": _draw_counts,
            "arrivals": _draw_counts, "exposure": draw_exposure}.get(f.test.design, _draw_along)
    draw = _draw_pile if f.test.kind == "pile" else _draw_along if f.evidence.get(
        "alone") else draw  # the last: a group without others to compare with
    draw = _draw_policy if "about" in f.evidence else draw  # the units of a named group
    if f.test.kind == SPELL:
        from natex.sweep.spell_figures import draw  # it is drawn with the tools of this module
    return _drawn(draw, table, f, out_dir, stem)


def _drawn(draw, table: ColumnTable, f: Finding, out_dir: str | Path, stem: str) -> FigurePaths:
    plt = mpl()
    with plt.rc_context(STYLE):
        fig = draw(plt, table, f)
        try:
            return store(fig, out_dir, stem)
        finally:
            plt.close(fig)


def _lines(f: Finding) -> tuple:
    """((level at the cutoff, slope) on the left, the same on the right)."""
    return f.evidence["lines"]["left"], f.evidence["lines"]["right"]


def _on(line, u: np.ndarray) -> np.ndarray:
    return line[0] + line[1] * u


def _draw_along(plt, table, f: Finding):
    t, others, whole = f.test, None, table
    limited = t.design == "within" and isinstance(table[t.group], Cut)
    if t.design == "within" or f.evidence.get("alone"):
        outside = table[t.group].values == 0
        others = t.group, *(table[k].values[outside] for k in (t.running, t.target))
        table = table.within(t.group)
    r, v = table[t.running], f.evidence["values"]
    fig, (ax, side) = _draw_break(
        plt, r, v, cutoff=t.cutoff, width=f.effect.bandwidth, lines=_lines(f),
        title=f.headline, method=_design(f), cut=cut_label(r, cut_words(r, t)),
        rows=table.rows_are, jump=t.kind == "jump", place=cut_place(r, t),
        others=None if limited else others, between=t.between or EVERYWHERE, outside=t.outside,
        whose=f" with {whole[t.group].among}" if limited else "", way=f.evidence.get("climb"))
    if "climb" in f.evidence:
        _on_the_way(ax, r.values, table[t.target].values, v.values, f.evidence["climb"])
    if t.kind == "kink":
        _placebo_panel(side, f, "slope change", v)
    if limited:
        beside_the_others(fig, ax, side, whole, f, others[1:])
    if isinstance(r, Made):
        ax.set_xlabel(axis_words(r))
    return fig


def _on_the_way(ax, x: np.ndarray, y: np.ndarray, used: np.ndarray, way: tuple) -> None:
    """The values of a change that takes several steps. They belong to neither line."""
    ok, on = np.isfinite(used), np.isfinite(y) & (x >= way[0]) & (x < way[1])
    if on.any() and np.allclose(used[ok], y[ok]):  # else the season was taken out of the others
        b = bin_series(x[on], 20)
        dots(ax, b.center, b.mean(y[on]), SOFT_INK)


def _draw_break(plt, r: Variable, v: Variable, *, cutoff: float, width: float, lines, title: str,
                method: str, cut: str, rows: str, jump: bool = True, place: float | None = None,
                others: tuple[str, np.ndarray, np.ndarray] | None = None, whose: str = "",
                between: tuple[float, float] = EVERYWHERE,
                outside: tuple[tuple[float, float], ...] = (), way: tuple | None = None):
    """Binned means and the fitted lines; for a jump also both sides, slid to the cutoff.

    ``cutoff`` is where the lines were fitted, the first row on the right side; ``place`` is
    where the cutoff is drawn, such as at 21 when that row is 21.04 years old. ``others`` are
    the name of the group that is shown, and x and y of the rows that are not in it. ``between``
    is where the same values break as well: what lies beyond was not used, and neither was what
    happened ``outside``, or on the ``way`` of a change that takes several steps.
    """
    x, y, c, h = r.values, v.values, cutoff, width
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    binary = v.kind == "binary"
    single = not binary and x.size <= 200  # few enough rows to show each of them
    n = x.size if single else min(60, max(12, x.size // 8))
    b = bin_series(x, n, split=(c, *(q for stretch in outside for q in stretch)))
    center, mean = b.center, b.mean(y)
    if binary:
        mean = np.clip(mean, 0, 1)  # without its season a share can leave 0 to 1
    what = f"every dot is one of the {rows}" if np.all(b.count == 1) and not v.rows else (
        f"dots are averages of {rows}")
    many = f"{x.size:,} {rows}" if not v.rows or others is not None else (
        f"{v.rows:,} {rows}, counted as {x.size:,}")  # those of one event are alike
    whose = whose if others is None else f" in {others[0]}"
    fig, (ax, side) = canvas(plt, title, textwrap.shorten(
        f"{method} · {many}{whose} · {what}", 130, placeholder=" ..."))
    place, (first, last) = c if place is None else place, between
    left_x = np.linspace(max(c - h, x.min(), first), place, 50)
    right_x = np.linspace(place, min(c + h, x.max(), last), 50)
    left_y, right_y = _on(lines[0], left_x - c), _on(lines[1], right_x - c)
    # what lies further away than the lines is grey, unless grey stands for the other rows
    far = [MUTED, MUTED] if others is None else SIDES
    if not binary and not single:
        order = np.argsort(x, kind="stable")[thin(np.arange(x.size), 2500).astype(int)]
        ax.scatter(x[order], y[order], s=7, color=np.where(x[order] < c, *far), linewidths=0,
                   zorder=2, alpha=float(np.clip(9 / np.sqrt(order.size), 0.12, 0.45)))
    used = (np.abs(center - c) < h) & (center >= first) & (center <= last)
    for m, color in ((center < c, far[0]), (center >= c, far[1])):
        dots(ax, center[m & ~used], mean[m & ~used], color, 22 if others is None else 12)
    for m, color in ((used & (center < c), SIDES[0]), (used & (center >= c), SIDES[1])):
        dots(ax, center[m], mean[m], color)
    own = tuple(ax.plot(*line, color=color, linewidth=2.4, zorder=4, solid_capstyle="round")[0]
                for line, color in zip(((left_x, left_y), (right_x, right_y)), SIDES))
    theirs = [] if others is None else _draw_others(ax, *others, own, c, binary, rows)
    cut_line(ax, place, cut)
    not_used(ax, between, outside, way)
    ax.set_ylim(*limits(mean if binary or single else y, mean, left_y, right_y, *theirs,
                        share=binary))
    pad = 0.02 * np.ptp(x)
    lo, hi = (x.min(), x.max()) if r.kind == "time" else np.quantile(x, [0.002, 0.998])
    ax.set_xlim(min(lo, c - 0.2 * h) - pad, max(hi, c + 0.2 * h) + pad)
    ax.grid(True, axis="y")
    format_axis(ax.xaxis, r, r.key)
    value_axis(ax.yaxis, v, rows)
    if not jump:
        return fig, (ax, side)

    near = (np.abs(x - c) < h) & (x >= first) & (x <= last)
    nx, ny = (center[used], mean[used]) if binary else (x[near], y[near])
    fitted = bool(np.isfinite(lines).all())
    if not fitted:  # two values show no line, so the rows are compared as they are
        lines = [(y[near & side].mean(), 0.0) for side in (x < c, x >= c)]
    # each value is slid along its own line to the cutoff, where the two sides are compared
    slid = [ny[s] - line[1] * (nx[s] - c) for s, line in zip((nx < c, nx >= c), lines)]
    words = ("just before", "just after") if r.kind == "time" else ("just below", "just above")
    raincloud(side, slid, labels=words, marks=[lines[0][0], lines[1][0]],
              bounds=(0, 1) if binary else (-np.inf, np.inf))
    same_scale(ax, side)
    value_axis(ax.yaxis, v, rows)
    format_axis(side.yaxis, v, "", logs_of(v))
    side.set_title("Moved to the cutoff along the lines" if fitted else
                   "The rows next to the cutoff", loc="left", color=SOFT_INK)
    return fig, (ax, side)


def not_used(ax, between: tuple[float, float] | None,
             outside: tuple[tuple[float, float], ...] = (), way: tuple | None = None) -> None:
    """Thin lines where the same values break as well, and what lies beyond them was not used;
    grey bands where they were left out, because what was different then ended again, and where a
    change takes several steps."""
    from matplotlib.patheffects import withStroke

    def words(what: str, x: float, side: int) -> None:
        ax.annotate(what, (x, 1.0), xycoords=("data", "axes fraction"), xytext=(3 * side, -3),
                    textcoords="offset points", rotation=90, va="top", fontsize=8, zorder=6,
                    ha={-1: "right", 0: "center", 1: "left"}[side], color=SOFT_INK,
                    path_effects=[withStroke(linewidth=2.5, foreground="white")])

    for x, side in zip(between or (), (-1, 1)):
        if np.isfinite(x):
            ax.axvline(x, color=MUTED, linewidth=1, dashes=(1, 2), zorder=1)
            words("breaks here too", x, side)
    for what, bands in (("left out", outside), ("step by step", [way] if way else [])):
        for a, b in bands:
            ax.axvspan(a, b, color=MUTED, alpha=0.18, linewidth=0, zorder=0)
            words(what, (a + b) / 2, 0)


def _draw_others(ax, group: str, x: np.ndarray, y: np.ndarray, own: tuple, c: float,
                 share: bool, rows: str) -> list[np.ndarray]:
    """What the rows outside a group do, as a grey line that starts anew at the cutoff ``c``: a
    jump of theirs would show as well. ``own`` are the lines of the group, for the legend."""
    from matplotlib.legend_handler import HandlerTuple

    ok = np.isfinite(x) & np.isfinite(y)
    b = bin_series(x[ok], min(60, max(12, int(ok.sum()) // 8)), split=c)
    mean, drawn, line = b.mean(y[ok]), [], None
    for m in (b.start < c, b.start >= c):
        if m.sum() > 2:
            smooth = _smooth(b.center[m], mean[m], b.count[m])
            drawn.append(np.clip(smooth, 0, 1) if share else smooth)
            line, = ax.plot(b.center[m], drawn[-1], color=MUTED, linewidth=2, zorder=3.5)
    ax.legend([own, *([] if line is None else [line])], [group, f"the other {rows}"],
              handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, loc="best", fontsize=8.5,
              frameon=True, framealpha=0.85, edgecolor="none", labelcolor=INK)
    return drawn


def column(name: str, values, scale: str = "linear") -> Variable:
    """A named column of another method as these figures take it; yes/no columns are shares."""
    x = np.asarray(values, dtype=float)
    known = set(np.unique(x[np.isfinite(x)]))
    flag = scale in ("flag", "level", "reported", "ended") or (
        scale in ("linear", "identity") and bool(known) and known <= {0.0, 1.0})
    return Variable(name, name, "binary" if flag else "numeric", x,
                    transform=scale if scale in ("log10", "date") else "flag" if flag
                    else "identity")


def break_figure(
    r: Variable, v: Variable, out_dir: str | Path, stem: str, *, cutoff: float, width: float,
    lines, title: str, method: str, cut: str, rows: str = "rows",
) -> FigurePaths:
    """The same picture for a jump that another method fitted.

    ``lines`` are ((level at the cutoff, slope) below, the same above) and ``width`` how far
    from the cutoff they were fitted, all in the units of ``r.values`` and ``v.values``.
    """
    plt = mpl()
    with plt.rc_context(STYLE):
        fig, _ = _draw_break(plt, r, v, cutoff=cutoff, width=width, lines=lines, title=title,
                             method=method, cut=cut, rows=rows)
        try:
            return store(fig, out_dir, stem)
        finally:
            plt.close(fig)


def same_scale(ax, side) -> None:
    """One value axis for both panels, wide enough for everything drawn in either."""
    lo = min(ax.get_ylim()[0], side.get_ylim()[0])
    hi = max(ax.get_ylim()[1], side.get_ylim()[1])
    ax.set_ylim(lo, hi)
    side.set_ylim(lo, hi)


def _compared(f: Finding, v: Variable | None) -> tuple[np.ndarray, float, str, str]:
    """(the same estimate elsewhere, this one measured like them, for which step a slope is told,
    why this one is not the size in the text), in the units of the text."""
    fake = np.asarray(f.evidence.get("placebo", []), dtype=float)
    fake, own = fake[np.isfinite(fake)], f.evidence.get("placebo_own", float("nan"))
    again = bool(fake.size) and np.isfinite(own)
    to, per = as_told(f, elsewhere=bool(fake.size))
    real = float(np.ravel(to(own if again else f.effect.estimate))[0])
    return to(fake), real, per, measured_again(f, v) if again else ""


def _placebo_panel(ax, f: Finding, what: str, v: Variable | None = None) -> None:
    """The effect among the same effects measured where nothing should happen, or among what
    else shows its size: ``evidence["beside"]`` then holds (label, title)."""
    names = {"did": "all other groups", "policy": "re-assigned at random",
             "trial": "drawn again at random"}
    label, title = f.evidence.get("beside", (names.get(f.test.design, "at other points"),
                                             f"The same {what} elsewhere"))
    fake, real, per, why = _compared(f, v)
    among_others(ax, fake, real, label, title, v, ci=as_told(f)[0](f.effect.ci))
    if f.test.kind == "kink":
        ax.set_ylabel(f"change of slope {per}".rstrip() + change_axis(ax.yaxis, v))
        ax.set_title(title, loc="left", color=SOFT_INK)
    if why:
        ax.set_xlabel(textwrap.fill(why, 42), fontsize=8.5)


def among_others(
    ax, others, real: float, label: str, title: str, v: Variable | None = None, *,
    ci: tuple[float, float] | None = None,
) -> None:
    """Raincloud of what the same estimate gives elsewhere, and a line at the real one; ``v``
    is the column in which they are differences. If there is nothing elsewhere, the interval
    ``ci`` of the real one takes its place; an empty ``label`` says that nobody looked."""
    fake = np.asarray(others, dtype=float)
    fake = fake[np.isfinite(fake)]
    values = np.r_[fake, real, 0.0]
    if fake.size:
        raincloud(ax, [fake], labels=[label], colors=[MUTED])
    else:
        ax.set_xticks([])
        ax.set_xlim(-0.5, 0.5)
        ends = np.asarray([real, real] if ci is None else ci, dtype=float)
        if np.isfinite(ends).all():
            values = np.r_[values, ends]
            ax.plot([0, 0], ends, color=VERMILLION, linewidth=2.4)
            dots(ax, np.zeros(1), np.array([real]), VERMILLION, 60)
            ax.axhline(0, color=AXIS, linewidth=1)
        if label:
            ax.text(0.5, 0.03, "nothing to compare with", transform=ax.transAxes, ha="center",
                    va="bottom", color=SOFT_INK)
    lo, hi = values.min(), values.max()
    ax.set_ylim(lo - 0.14 * (hi - lo), hi + 0.14 * (hi - lo))
    if label:
        ax.axhline(real, color=VERMILLION, linewidth=2)
        ax.annotate("this one", (0.98, real), xycoords=("axes fraction", "data"),
                    xytext=(0, 4), textcoords="offset points", ha="right", va="bottom", color=INK,
                    fontsize=9.5, fontweight="bold")
    ax.set_title(f"{title}{change_axis(ax.yaxis, v)}", loc="left", color=SOFT_INK)
    ax.set_ylabel("")


def _draw_did(plt, table, f: Finding):
    t = f.test
    r, v, g = table[t.running], f.evidence["values"], table[t.group]
    s, c = f.evidence["series"], t.cutoff
    own, rest, rows = int(s.n_treated.sum()), int(s.n_control.sum()), table.rows_are
    many = f"{own:,} {rows} with {called(g)}, {rest:,} others" if not v.rows else (
        f"{v.rows:,} {rows}, counted as {own:,} with {called(g)} and {rest:,} others")
    note = f"{_design(f)} · {many}"
    fig, (ax, side) = canvas(plt, f.headline, textwrap.shorten(note, 120, placeholder=" ..."))
    base, drift = f.evidence["gap_line"]
    after, jump = s.start >= c, t.kind == "jump"
    parts = (~after, after) if jump else (np.ones(after.size, dtype=bool),)
    smooth = np.empty(after.size)  # the others may jump there as well
    for m in parts:
        smooth[m] = _smooth(s.center[m], s.control[m], s.n_control[m])
    u = s.center - c
    expected = smooth + base + drift * u
    actual = expected + f.effect.estimate * (after if jump else np.clip(u, 0, None))
    for m in parts:  # the lines lie among the dots: on average they are what the sentence says
        off = np.average((s.treated - actual)[m], weights=s.n_treated[m])
        expected[m] += off
        actual[m] += off
    share = v.kind == "binary"
    if share:
        expected, actual = np.clip(expected, 0, 1), np.clip(actual, 0, 1)
    beyond = np.zeros(0)
    if t.between is not None:  # what follows the next break is shown, but was not used
        far = group_series(r.values, v.values, g.values, split=c, panel=table.periods(r.key))
        out = (far.center < t.between[0]) | (far.center > t.between[1])
        for y, color in ((far.control, MUTED), (far.treated, SIDES[0]), (far.treated, SIDES[1])):
            m = out if color == MUTED else out & ((far.start >= c) == (color == SIDES[1]))
            ax.scatter(far.center[m], y[m], s=16, color=color, alpha=0.35, linewidths=0, zorder=2)
        beyond = np.r_[far.control[out], far.treated[out]]
    dots(ax, s.center, s.control, MUTED, 20)
    dots(ax, s.center[~after], s.treated[~after], SIDES[0], 26)
    dots(ax, s.center[after], s.treated[after], SIDES[1], 26)
    for m, label in zip(parts, ("all others", None), strict=False):
        ax.plot(s.center[m], smooth[m], color=MUTED, linewidth=2, label=label, zorder=4)
    ax.plot(s.center[~after], actual[~after], color=SIDES[0], linewidth=2.4, zorder=4,
            label=f"{who(g)}, before")
    ax.plot(s.center[after], actual[after], color=SIDES[1], linewidth=2.4, zorder=4,
            label=f"{who(g)}, after")
    ax.plot(s.center[after], expected[after], color=SIDES[0], linewidth=1.8, dashes=(3, 2),
            zorder=4, label=f"{who(g)}, if " + (
                "it had drifted on as before" if drift else "parallel to the others"))
    cut_line(ax, cut_place(r, t), cut_words(r, t))
    not_used(ax, t.between, t.outside, f.evidence.get("climb"))
    ax.set_ylim(*limits(np.r_[s.treated, s.control, beyond], expected, actual, share=share))
    ax.grid(True, axis="y")
    _legend_below(ax)
    format_axis(ax.xaxis, r, r.key)
    value_axis(ax.yaxis, v, table.rows_are)
    gap = s.treated - smooth
    if t.kind == "jump":
        flat = gap - drift * u  # the drift that was there anyway is taken out
        raincloud(side, [flat[~after], flat[after]], labels=("before", "after"),
                  marks=[base, base + f.effect.estimate])
        side.axhline(0, color=AXIS, linewidth=1)
        unit = change_axis(side.yaxis, v)
        side.set_title(f"Gap to the others{unit}", loc="left", color=SOFT_INK)
        side.set_xlabel("one dot per period")
    else:
        _placebo_panel(side, f, "bend", v)
    return fig


def _legend_below(ax, columns: int = 2) -> None:
    """A legend under the axis, where it covers no dot."""
    ax.figure.subplots_adjust(bottom=0.24)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=columns, fontsize=8.5,
              frameon=False, labelcolor=INK, columnspacing=1.6, handlelength=2.2)


def _smooth(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted running line through the comparison series (tricube, a fifth of the range)."""
    h = max(0.12 * np.ptp(x), 1e-12)
    out = np.empty_like(y)
    for i, at in enumerate(x):
        d = np.abs(x - at) / np.maximum(h, np.sort(np.abs(x - at))[min(4, x.size - 1)] * 1.01)
        k = w * np.clip(1 - d**3, 0, None) ** 3
        m = np.average(x, weights=k)
        sxx = np.average((x - m) ** 2, weights=k)
        slope = np.average((x - m) * y, weights=k) / sxx if sxx > 0 else 0.0
        out[i] = np.average(y, weights=k) + slope * (at - m)
    return out


def _draw_policy(plt, table, f: Finding):
    """The units with and without a policy. If the finding is about one named group,
    ``evidence["about"]`` holds its name and what happened to it ("" if no column says so)."""
    t = f.test
    r, v, p = table[t.running], table[t.target], table[t.group]
    e = f.evidence["adoption"]
    path = e.trajectories
    group, event = f.evidence.get("about", ("", " ".join(policy_words(p))))
    names = ("units that never adopt", "adopting units, if they had not", "adopting units")
    note = f"{_design(f)} · {e.n_treated} adopting and {e.n_control} other units"
    if group:
        names = "all others", f"{group}, if parallel to the others", group
        note = (f"{DESIGN_NAMES['did', 'jump']} · {group} is {e.n_treated} of "
                f"{e.n_treated + e.n_control} units")
    when, end = path["time"], path.get("end", np.zeros(0))
    first, half = path["adoption"][0], 0.5 * float(np.min(np.diff(when)))
    after, passing = when >= first, end.size >= 0.8 * e.n_treated
    often = len(e.stretches) > 0  # it comes and goes
    if often:
        names = ("units without it", "units that have it at times, without its effect",
                 "units that have it at times")
        note = f"{_design(f)} · {e.n_treated} units with it at times and {e.n_control} others"
        after[:] = True
    elif passing:
        names = ("units without it", "units with it, if they had not had it", "units with it")
        note = f"{_design(f)} · {e.n_treated} units with it for a while and {e.n_control} others"
        after &= when < end[-1]
    fig, (ax, side) = canvas(plt, f.headline, f"{note}, {e.n_periods} periods")
    way = f.evidence.get("climb")
    apart = [~after, after] if way else [np.ones(when.size, dtype=bool)]  # no line over the way
    for m, label in zip(apart, (names, (None,) * 3), strict=False):
        ax.plot(when[m], path["control"][m], color=MUTED, linewidth=2, label=label[0])
        ax.plot(when[m], path["counterfactual"][m], color=SIDES[0], linewidth=1.8, dashes=(3, 2),
                label=label[1])
        ax.plot(when[m], path["treated"][m], color=SIDES[1], linewidth=2.4, label=label[2])
    dots(ax, when, path["treated"], SIDES[1], 26)
    if way:
        whole = f.evidence["whole"]
        on = (whole["time"] >= way[0]) & (whole["time"] < way[1])
        for of, color in (("control", MUTED), ("treated", SIDES[1])):  # in no line, so open
            ax.scatter(whole["time"][on], whole[of][on], s=24, color="white", edgecolors=color,
                       linewidths=1.6, zorder=5)
        not_used(ax, None, way=way)
    ax.fill_between(when, path["counterfactual"], path["treated"], where=after, color=SIDES[1],
                    alpha=0.12, linewidth=0)
    if often:  # where most of these units have it
        share = np.array([e.stretches[(e.stretches[:, 0] <= x) & (e.stretches[:, 1] > x), 2].sum()
                          for x in when]) / e.n_treated
        for x in when[share > 0.5] if share.min() <= 0.2 and share.max() >= 0.8 else ():
            ax.axvspan(x - half, x + half, color=SIDES[1], alpha=0.07, linewidth=0)
    elif passing:
        ax.axvspan(first - half, end[-1] - half, color=SIDES[1], alpha=0.07, linewidth=0)
        for at in (first, end[-1]):
            cut_line(ax, at - half, "")
        state = "suspended" if p.transform == "ended" else "in force"
        above_the_plot(ax, (first + end[-1]) / 2 - half, f"{p.level or p.key} {state}")
    else:
        cut_line(ax, first - (0.0 if way else half),
                 f"{event}, {r.show(first)}" if event else r.show(first))
    ax.grid(True, axis="y")
    ax.legend(loc="best", fontsize=8.5, frameon=True, framealpha=0.85, edgecolor="none",
              labelcolor=INK)
    format_axis(ax.xaxis, r, r.key)
    value_axis(ax.yaxis, v, table.rows_are)
    _placebo_panel(side, f, "effect", v)
    return fig


def _draw_waves(plt, table, f: Finding):
    """Both groups before and after, every value, and where the group would have gone."""
    t = f.test
    v, late, g = table[t.target], table[t.running], table[t.group]
    e, share = f.evidence["waves"], v.kind == "binary"
    n = e.counts
    rest, own = n[:, 1] if table.side_by_side else n.sum(axis=1)  # one row of the file each
    note = f"{_design(f)} · {int(own):,} {table.rows_are} with {called(g)}, {int(rest):,} others"
    fig, (ax, side) = canvas(plt, f.headline, textwrap.shorten(note, 120, placeholder=" ..."))
    cells = [v.values[(g.values == i) & (late.values == j) & np.isfinite(v.values)]
             for i in (0, 1) for j in (0, 1)]
    colors = [MUTED, MUTED, SIDES[0], SIDES[1]]
    labels = [textwrap.fill(name, 18) for name in f.evidence["settings"]] * 2
    level = e.means.ravel()
    if share:
        error = 1.96 * np.sqrt(level * (1 - level) / n.ravel())
        for i, color in enumerate(colors):
            ax.plot([i, i], [level[i] - error[i], level[i] + error[i]], color=color, linewidth=2.4)
            dots(ax, np.array([i]), level[[i]], color, 60)
        ax.set_xticks(range(4), labels)
        ax.set_xlim(-0.5, 3.5)
    else:
        raincloud(ax, cells, labels=labels, colors=colors)
    ax.plot([0, 1], level[:2], color=MUTED, linewidth=2, zorder=4, label="all others")
    ax.plot([2, 3], level[2:], color=SIDES[1], linewidth=2.4, zorder=4, label=who(g))
    ax.plot([2, 3], [level[2], level[2] + level[1] - level[0]], color=SIDES[0], linewidth=1.8,
            dashes=(3, 2), zorder=4, marker="D", markevery=[1], markerfacecolor="white",
            markersize=7, label=f"{who(g)}, if changed like the others")
    ax.grid(True, axis="y")
    _legend_below(ax, 3)
    value_axis(ax.yaxis, v, table.rows_are)
    _changes_panel(side, v, e, [c.std(ddof=1) / np.sqrt(c.size) for c in cells], who(g),
                   "from before to after" if _timed(f) else "between the two settings")
    return fig


def _changes_panel(ax, v: Variable, e, errors, group: str, which: str) -> None:
    """How much both groups changed; the effect is the distance between the two."""
    change = e.means[:, 1] - e.means[:, 0]
    error = 1.96 * np.hypot(errors[::2], errors[1::2])
    for i, color in enumerate((MUTED, SIDES[1])):
        ax.plot([i, i], change[i] + error[i] * np.array([-1, 1]), color=color, linewidth=2.4)
        dots(ax, np.array([i]), change[[i]], color, 60)
    ax.axhline(change[0], color=MUTED, linewidth=1.2, dashes=(3, 2), zorder=1)
    ax.set_xticks([0, 1], ["all others", textwrap.shorten(group, 24, placeholder=" ...")])
    ax.set_xlim(-0.5, 1.5)
    ax.grid(True, axis="y")
    unit = change_axis(ax.yaxis, v)
    ax.set_title(f"Change {which}{unit}", loc="left", color=SOFT_INK)


def _draw_trial(plt, table, f: Finding):
    """Every value under both settings; units seen under both are linked and their own
    differences shown."""
    v, c, arms = table[f.test.target], f.evidence["trial"], f.evidence["arms"]
    no, yes = settings(arms.on, arms.other)
    n = c.counts
    who_is = f"each {arms.block} under both settings ({c.units:,} of them)" if c.paired else (
        f"compared by {arms.whole} ({c.units:,} of them)" if arms.whole else
        f"{n[1]:,} {table.rows_are} with {yes}, {n[0]:,} with {no}")
    fig, (ax, side) = canvas(plt, f.headline, textwrap.shorten(
        f"{_design(f)} · {who_is}", 120, placeholder=" ..."))
    names = [textwrap.fill(no, 28), textwrap.fill(yes, 28)]
    level = np.array(c.means)
    if v.kind == "binary" and not (c.paired and np.unique(c.differences).size > 5):
        error = 1.96 * np.sqrt(np.clip(level * (1 - level), 0, None) / np.array(n))
        for i, color in enumerate(SIDES):
            ax.plot([i, i], [level[i] - error[i], level[i] + error[i]], color=color, linewidth=2.4)
            dots(ax, np.array([i]), level[[i]], color, 60)
        ax.set_xticks([0, 1], names)
        ax.set_xlim(-0.5, 1.5)
    else:
        if c.paired:
            up = np.sign(c.differences) == np.sign(c.estimate)
            for m, style in ((up, "-"), (~up, ":")):
                ax.plot([0, 1], np.stack(c.values)[:, m], color=MUTED, linewidth=0.9, zorder=1,
                        alpha=float(np.clip(6 / np.sqrt(c.units), 0.12, 0.6)), linestyle=style)
        raincloud(ax, c.values, labels=names, marks=level)
        many = np.concatenate(c.values)
        if many.size >= 100:
            ax.set_ylim(*limits(many, level))
    ax.plot([0, 1], level, color=INK, linewidth=2, zorder=4)
    ax.grid(True, axis="y")
    value_axis(ax.yaxis, v, table.rows_are)
    if not c.paired:
        _placebo_panel(side, f, "difference", v)
        return fig
    raincloud(side, [c.differences], labels=[""], colors=[SIDES[1]], marks=[c.estimate])
    side.plot([0, 0], c.ci, color=INK, linewidth=2, zorder=6)
    side.axhline(0, color=AXIS, linewidth=1)
    if c.units >= 100:
        side.set_ylim(*limits(c.differences, np.zeros(1)))
    unit = change_axis(side.yaxis, v)
    side.set_title(f"Difference within the same {arms.block}{unit}", loc="left", color=SOFT_INK)
    return fig


def _draw_feast(plt, table, f: Finding):
    """Day by day around a feast, all years together, and every year by itself."""
    from matplotlib.ticker import MaxNLocator

    t, (feast, m, c) = f.test, f.evidence["feast"]
    v, rows = table[t.target] if t.target in table else None, table.rows_are
    n = f"{m.n[1]:,} {one_of(rows) if m.n[1] == 1 else rows}"
    fig, (ax, side) = canvas(plt, f.headline, f"{_design(f)} · {m.told.sum()} years · {n} on the "
                             f"days of the feast, {m.n[0]:,} on the days beside them")
    on = (c.day >= 0) & (c.day < feast.days)
    ax.axvspan(-0.5, feast.days - 0.5, color=SIDES[1], alpha=0.08, linewidth=0)
    above_the_plot(ax, feast.days / 2 - 0.5, feast.name)
    for days, color in ((~on, SIDES[0]), (on, SIDES[1])):
        if v is None:
            ax.bar(c.day[days], c.seen[days], width=0.82, color=color, alpha=0.55, linewidth=0)
        else:
            dots(ax, c.day[days], c.seen[days], color, 40)
    ax.plot(c.day, c.usual, color=INK, linewidth=1.8, dashes=(3, 2), zorder=4,
            label="the same days in years without it")
    if v is not None:
        ax.set_ylim(*limits(np.r_[c.seen, c.usual], c.seen, c.usual, share=v.kind == "binary"))
    ax.set_xticks(np.arange(-feast.beside, feast.days + feast.beside + 1, 7))
    ax.set_xlim(-feast.beside - 0.7, feast.days + feast.beside - 0.3)
    ax.set_xlabel(f"days since {feast.begin}")
    ax.grid(True, axis="y")
    ax.legend(loc="best", fontsize=8.5, frameon=True, framealpha=0.85, edgecolor="none",
              labelcolor=INK)
    if v is None:  # how many there were each year, and how many the days beside let one expect
        few = c.seen.max() < 10
        format_axis(ax.yaxis, None, f"number of {rows} per day, all years together")
        there = m.own * m.weight
        each = [(m.weight - there) * m.same / (1 - m.same), there]
        title = f"Number of {rows}, every year"
    else:
        few = False
        value_axis(ax.yaxis, v, rows)
        if v.kind != "binary":  # see ``course``
            ax.set_ylabel(f"{ax.get_ylabel()}\n(every year at the same level)")
        each = [np.where(np.isfinite(m.own), x, np.nan) for x in (m.same, m.own)]
        title = "Difference to the days beside"
    weight = np.ones(m.own.size) if v is None else m.weight
    raincloud(side, [x[m.told] for x in each], labels=("these days\nwithout it", "at the feast"),
              marks=[float(np.average(x[m.told], weights=weight[m.told])) for x in each],
              bounds=(0, np.inf) if v is None else (-np.inf, np.inf))
    if v is None:
        format_axis(side.yaxis, None, "")
    else:
        side.axhline(0, color=AXIS, linewidth=1)
        title += change_axis(side.yaxis, v)
    if few:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    side.set_title(title, loc="left", color=SOFT_INK)
    side.set_xlabel("one dot per year")
    return fig


def _draw_counts(plt, table, f: Finding):
    t = f.test
    r = table[t.running]
    edges, z, c = f.evidence["edges"], f.evidence["counts"], t.cutoff
    n = _rows_to_count(z)
    center, width = edges[:-1] + np.diff(edges) / 2, np.diff(edges)
    h, (first, last) = f.effect.bandwidth, t.between or EVERYWHERE
    step = step_name(float(edges[1] - edges[0]), r)
    what = f.evidence["arrivals"].named(table.rows_are)
    note = f"{_design(f)} · {int(round(np.nansum(n))):,} {what}, counted per {step}"
    fig, (ax, side) = canvas(plt, f.headline, note)
    after = center >= c
    used = (np.abs(center - c) < h) & (center >= first) & (center <= last) & np.isfinite(n)
    for m, color in ((~used, MUTED), (used & ~after, SIDES[0]), (used & after, SIDES[1])):
        ax.bar(center[m], n[m], width=0.82 * width[m], color=color, alpha=0.55, linewidth=0)
    left_x, right_x = (np.linspace(*q, 50) for q in (
        (max(c - h, edges[0], first), c), (c, min(c + h, edges[-1], last))))
    for x, line, spread, color in zip((left_x, right_x), _lines(f), f.evidence["spread"], SIDES):
        ax.plot(x, _rows_to_count(_on(line, x - c), spread), color=color, linewidth=2.4)
    cut_line(ax, c, cut_words(r, t))
    not_used(ax, t.between, t.outside, f.evidence.get("climb"))
    ax.grid(True, axis="y")
    format_axis(ax.xaxis, r, r.key)
    format_axis(ax.yaxis, None, _measured(f"number of {what} per {step}",
                                          season=f.evidence["season"]))
    if t.kind == "jump":
        raincloud(side, [n[used & ~after], n[used & after]],
                  labels=("before", "after") if r.kind == "time" else ("below", "above"),
                  marks=[float(_rows_to_count(z)) for z in (f.effect.left, f.effect.right)],
                  bounds=(0, np.inf))
        same_scale(ax, side)
        side.set_title(f"Per bar, near the {'date' if r.kind == 'time' else 'cutoff'}", loc="left",
                       color=SOFT_INK)
        format_axis(side.yaxis, None, "")
    else:
        _placebo_panel(side, f, "bend")
    return fig


def _draw_pile(plt, table, f: Finding):
    r = table[f.test.running]
    return pile_axes(plt, f.headline, f.evidence["pile"], cut_words(r, f.test), table.rows_are)


def pile_axes(plt, title: str, item: dict, at: str, rows: str = "rows"):
    """Rows per bin around a threshold and the curve through the bins away from it."""
    edges, seen, usual = (np.asarray(item[k], dtype=float)
                          for k in ("edges", "observed", "expected"))
    center, width = (edges[:-1] + edges[1:]) / 2, np.diff(edges)
    lo, hi = item["window"]
    near = (center > lo) & (center < hi)
    below = center < item["threshold"]
    note = (f"Bunching · {int(seen.sum()):,} {rows} near {at}, counted in steps of "
            f"{tick_text(float(width[0]))}")
    fig, (ax, side) = canvas(plt, title, note)
    for m, color, name in ((~near, MUTED, "other bins"), (near & below, SIDES[0], "just below"),
                           (near & ~below, SIDES[1], "at or just above")):
        ax.bar(center[m], seen[m], width=0.84 * width[m], color=color, alpha=0.6, linewidth=0,
               label=name)
    ax.plot(center, usual, color=INK, linewidth=1.8, dashes=(3, 2), zorder=4,
            label="expected from the other bins")
    cut_line(ax, item["threshold"], at)
    ax.grid(True, axis="y")
    ax.legend(loc="best", fontsize=8.5, frameon=True, framealpha=0.85, edgecolor="none",
              labelcolor=INK)
    format_axis(ax.xaxis, None, item["column"])
    format_axis(ax.yaxis, None, f"number of {rows}")
    more = seen - usual
    raincloud(side, [more[~near], more[near & below], more[near & ~below]],
              labels=("other\nbins", "just\nbelow", "at or\nabove"), colors=[MUTED, *SIDES])
    side.axhline(0, color=AXIS, linewidth=1)
    side.set_title(f"{rows.capitalize()} more than expected, per bin", loc="left", color=SOFT_INK)
    format_axis(side.yaxis, None, "")
    return fig


# ---------------------------------------------------------------------------------------
# support figure
# ---------------------------------------------------------------------------------------


def support_figure(
    table: ColumnTable, f: Finding, out_dir: str | Path, stem: str = "support"
) -> FigurePaths | None:
    """Placebo raincloud, sensitivity to the window, and the treatment behind a size per unit, each
    if there is one; None without any."""
    from natex.sweep.per_unit import draw_treatment  # it needs this module

    t = f.test
    if t.design == "exposure":
        from natex.sweep.exposed import draw_slopes  # it needs the axes of this file

        return _drawn(draw_slopes, table, f, out_dir, stem)
    v = table[t.target] if t.target in table else None
    if t.kind != "kink" and "counts" in f.evidence:  # numbers of rows are compared as ratios
        v = column("", [], "log10")
    fake = _compared(f, v)[0]
    widths = {m: w for m, w in sorted((f.evidence.get("widths") or {}).items()) if np.isfinite(w)}
    treated = "treatment" in f.evidence
    if fake.size < 3 and len(widths) < 2 and not treated:
        return None
    more, height = room_for_groups(f)  # schools that are compared at cutoffs of their own
    other = len(widths) >= 2 and not (treated and more)  # four pictures are too many
    ratios = [1.5] * (fake.size > 0) + [1.0] * other + [1.0] * treated + [1.2] * more
    plt = mpl()
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(ratios), figsize=(10.4, height), width_ratios=ratios,
                                 squeeze=False)
        try:
            fig.subplots_adjust(left=0.085, right=0.985, bottom=0.5 / height,
                                top=1 - 0.5 / height, wspace=0.24 + 0.1 * more)
            axes = list(axes[0])
            left = iter(axes)
            if fake.size:
                _elsewhere(fig, next(left), f, v)
            if other:
                _other_widths(next(left), f, v, widths)
            if treated:  # one more picture leaves less room for the titles
                draw_treatment(next(left), f, table.rows_are)
                fig.set_figheight(max(2.9, height))
                fig.subplots_adjust(top=0.74, wspace=0.32)
                for ax, part in zip(axes, ratios, strict=True):
                    ax.set_title(textwrap.fill(ax.get_title("left"), int(105 * part / sum(ratios))),
                                 loc="left", color=SOFT_INK, pad=16)
            if more:
                group_panel(axes, f, v, table[f.test.running].by)
            return store(fig, out_dir, stem)
        finally:
            plt.close(fig)


def _elsewhere(fig, ax, f: Finding, v: Variable | None) -> None:
    """The effect among the same estimates where nothing should happen."""
    fake, real, per, why = _compared(f, v)
    n = f"{fake.size:,}"
    where = {
        "did": f"for {n} other groups, same date",
        "exposure": f"for {n} shuffles of the amounts",
        "policy": f"for {n} random assignments of the policy",
        "dose": f"for {n} random assignments of the steps",
        "waves": f"for {n} other groups, same {'periods' if _timed(f) else 'settings'}",
        "trial": f"in {n} other draws of the lot", "feast": f"for {n} other calendars",
        "its": f"at {n} other dates", "arrivals": f"at {n} other dates",
    }.get(f.test.design, f"at {n} other cutoffs")
    where = f"for {n} other stretches of the same length" if f.test.kind == SPELL else (
        f"for {n} groups drawn at random") if "about" in f.evidence else where
    raincloud(ax, [fake], labels=[""], colors=[MUTED], orientation="horizontal")
    ax.axvline(real, color=VERMILLION, linewidth=2)
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.annotate("this effect", (real, 1.0), xycoords=("data", "axes fraction"), xytext=(0, 3),
                textcoords="offset points", ha="center", va="bottom", fontsize=9, color=INK,
                fontweight="bold")
    unit = change_axis(ax.xaxis, v)
    slope = f": change of slope {per}".rstrip() if f.test.kind == "kink" else (
        f", {f.evidence['per']}" if "per" in f.evidence else "")
    ax.set_title(f"Same estimate {where}{slope}{unit}", loc="left", color=SOFT_INK, pad=16)
    if why:
        lines = textwrap.wrap(why, 100 if len(fig.axes) > 1 else 150)
        ax.set_xlabel("\n".join(lines), fontsize=8.5, loc="left")
        fig.subplots_adjust(bottom=0.2 + 0.06 * len(lines))


def _other_widths(ax, f: Finding, v: Variable | None, widths: dict[float, float]) -> None:
    """The same estimate when more or fewer rows around the cutoff are used."""
    to, curve = as_told(f)[0], by_a_curve(f.test)
    for i, (m, w) in enumerate(widths.items()):
        ax.plot(np.ravel(to(w)), [i], marker="o", markersize=8, markeredgecolor="white",
                color=VERMILLION if m == 1.0 else MUTED, markeredgewidth=1.2)
    ax.plot(np.ravel(to(f.effect.ci)), [list(widths).index(1.0) if 1.0 in widths else 0] * 2,
            color=VERMILLION, linewidth=2, zorder=1)
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.set_yticks(range(len(widths)), ["in the text" if curve and m == 1.0 else f"{100 * m:.0f}%"
                                       for m in widths])
    ax.set_ylim(-0.6, len(widths) - 0.4)
    ax.grid(True, axis="x")
    change_axis(ax.xaxis, v)
    ax.set_title("Two straight lines in other windows" if curve else
                 "Same estimate with other window widths", loc="left", color=SOFT_INK, pad=16)


__all__ = ["among_others", "break_figure", "canvas", "column", "format_axis", "lead_figure",
           "limits", "store", "support_figure"]
