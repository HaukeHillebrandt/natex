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

from natex.data.parse import decimal_year_to_date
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
from natex.sweep.findings import (
    Finding,
    cut_place,
    cut_words,
    name_of,
    policy_words,
    step_name,
    who,
)
from natex.words import tick_text

DPI = 200
DESIGN_NAMES = {
    ("rd", "jump"): "Regression discontinuity", ("rd", "kink"): "Regression kink",
    ("within", "jump"): "Regression discontinuity in one group",
    ("within", "kink"): "Regression kink in one group",
    ("its", "jump"): "Interrupted time series", ("its", "kink"): "Interrupted time series",
    ("did", "jump"): "Difference-in-differences", ("did", "kink"): "Difference-in-differences",
    ("policy", "jump"): "Difference-in-differences with a policy switch",
    ("waves", "jump"): "Difference-in-differences with two periods",
    ("trial", "jump"): "Experiment",
    ("density", "jump"): "Jump in the density", ("density", "pile"): "Bunching",
    ("arrivals", "jump"): "Interrupted count series",
    ("arrivals", "kink"): "Interrupted count series",
}


def _rows_to_count(z: np.ndarray) -> np.ndarray:
    return np.maximum((np.asarray(z, dtype=float) / 2) ** 2 - 3 / 8, 0.0)


def _design(f: Finding) -> str:
    return DESIGN_NAMES[f.test.design, f.test.kind]


# ---------------------------------------------------------------------------------------
# axes in the units a reader knows
# ---------------------------------------------------------------------------------------


def format_axis(axis, v: Variable | None, label: str) -> None:
    """Readable ticks: dates, powers of ten, percent."""
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    lo, hi = sorted(axis.get_view_interval())
    if v is not None and v.kind == "binary":
        axis.set_major_formatter(FuncFormatter(lambda x, _: f"{100 * x:.0f}%"))
    elif v is not None and v.transform == "log10":
        if hi - lo >= 2:
            step = max(1, int(np.ceil((hi - lo) / 7)))
            axis.set_major_locator(MaxNLocator(nbins=7, integer=True, steps=[1, 2, 5, 10]))
            ticks = np.arange(np.ceil(lo), hi + 1e-9, step)
        else:
            raw = [m * 10.0**k for k in range(int(np.floor(lo)), int(np.ceil(hi)) + 1)
                   for m in ((1, 2, 5) if hi - lo > 0.8 else (1, 1.5, 2, 3, 4, 5, 7))]
            ticks = np.log10([r for r in raw if lo <= np.log10(r) <= hi])
        if len(ticks) >= 2:
            axis.set_ticks(ticks)
        axis.set_major_formatter(FuncFormatter(lambda x, _: tick_text(float(f"{10.0**x:.3g}"))))
    elif v is not None and v.transform == "date":
        if hi - lo >= 3:
            axis.set_major_locator(MaxNLocator(nbins=8, integer=True))
            axis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0f}"))
        else:
            axis.set_major_locator(MaxNLocator(nbins=6))
            axis.set_major_formatter(
                FuncFormatter(lambda x, _: decimal_year_to_date(x).strftime("%b %Y")))
    elif v is not None and v.kind == "time":
        axis.set_major_locator(MaxNLocator(nbins=8, integer=True))
        axis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0f}"))
    else:
        axis.set_major_formatter(FuncFormatter(lambda x, _: tick_text(x)))
    axis.set_label_text(textwrap.shorten(label, 70, placeholder=" ...") if axis.axis_name == "x"
                        else textwrap.fill(label, 46, max_lines=2, placeholder=" ..."))


def change_axis(axis, v: Variable | None) -> str:
    """Readable ticks for differences in ``v``, and their unit for the title: shares differ in
    points, and what is drawn on a logarithmic scale by a factor."""
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    if v is not None and v.kind == "binary":
        axis.set_major_formatter(FuncFormatter(lambda x, _: tick_text(round(100 * x, 1))))
        return ", in points"
    if v is None or v.transform != "log10":
        axis.set_major_formatter(FuncFormatter(lambda x, _: tick_text(x)))
        return ""
    lo, hi = sorted(axis.get_view_interval())
    if hi - lo < 1:
        ticks = MaxNLocator(nbins=6).tick_values(10.0**lo, 10.0**hi)
    else:
        digits = (1, 2, 5) if hi - lo < 2 else (1, 3) if hi - lo < 4 else (1,)
        ticks = np.array([m * 10.0**k for k in range(int(np.floor(lo)), int(np.ceil(hi)) + 1)
                          for m in digits])
    ticks = np.log10(ticks[ticks > 0])
    axis.set_ticks(ticks[(ticks >= lo) & (ticks <= hi)])
    axis.set_major_formatter(FuncFormatter(lambda x, _: f"×{tick_text(float(f'{10.0**x:.3g}'))}"))
    return ", as a factor"


def _measured(v: Variable | str, rows: str = "", season: str | None = None) -> str:
    """The name on the value axis, and what was taken out of the values."""
    every = season if isinstance(v, str) else v.season
    out = {None: "", "year": ", without its season"}.get(every, f", without its {every} pattern")
    return (v if isinstance(v, str) else name_of(v, rows)) + out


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
    plt = mpl()
    draw = {"did": _draw_did, "policy": _draw_policy, "waves": _draw_waves,
            "trial": _draw_trial, "density": _draw_counts,
            "arrivals": _draw_counts}.get(f.test.design, _draw_along)
    draw = _draw_pile if f.test.kind == "pile" else draw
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
    t, others = f.test, None
    if t.design == "within":
        outside = table[t.group].values == 0
        others = t.group, *(table[k].values[outside] for k in (t.running, t.target))
        table = table.within(t.group)
    r, v = table[t.running], f.evidence["values"]
    fig, (_, side) = _draw_break(
        plt, r, v, cutoff=t.cutoff, width=f.effect.bandwidth, lines=_lines(f),
        title=f.headline, method=_design(f), cut=cut_words(r, t), rows=table.rows_are,
        jump=t.kind == "jump", place=cut_place(r, t), others=others)
    if t.kind == "kink":
        _placebo_panel(side, f, "slope change")
    return fig


def _draw_break(plt, r: Variable, v: Variable, *, cutoff: float, width: float, lines, title: str,
                method: str, cut: str, rows: str, jump: bool = True, place: float | None = None,
                others: tuple[str, np.ndarray, np.ndarray] | None = None):
    """Binned means and the fitted lines; for a jump also both sides, slid to the cutoff.

    ``cutoff`` is where the lines were fitted, the first row on the right side; ``place`` is
    where the cutoff is drawn, such as at 21 when that row is 21.04 years old. ``others`` are
    the name of the group that is shown, and x and y of the rows that are not in it.
    """
    x, y, c, h = r.values, v.values, cutoff, width
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    binary = v.kind == "binary"
    single = not binary and x.size <= 200  # few enough rows to show each of them
    n = x.size if single else min(60, max(12, x.size // 8))
    b = bin_series(x, n, split=c)
    center, mean = b.center, b.mean(y)
    if binary:
        mean = np.clip(mean, 0, 1)  # without its season a share can leave 0 to 1
    what = f"every dot is one of the {rows}" if np.all(b.count == 1) else (
        f"dots are averages of {rows}")
    whose = "" if others is None else f" in {others[0]}"
    fig, (ax, side) = canvas(plt, title, textwrap.shorten(
        f"{method} · {x.size:,} {rows}{whose} · {what}", 130, placeholder=" ..."))
    place = c if place is None else place
    left_x = np.linspace(max(c - h, x.min()), place, 50)
    right_x = np.linspace(place, min(c + h, x.max()), 50)
    left_y, right_y = _on(lines[0], left_x - c), _on(lines[1], right_x - c)
    # what lies further away than the lines is grey, unless grey stands for the other rows
    far = [MUTED, MUTED] if others is None else SIDES
    if not binary and not single:
        order = np.argsort(x, kind="stable")[thin(np.arange(x.size), 2500).astype(int)]
        ax.scatter(x[order], y[order], s=7, color=np.where(x[order] < c, *far), linewidths=0,
                   zorder=2, alpha=float(np.clip(9 / np.sqrt(order.size), 0.12, 0.45)))
    used = np.abs(center - c) < h
    for m, color in ((center < c, far[0]), (center >= c, far[1])):
        dots(ax, center[m & ~used], mean[m & ~used], color, 22 if others is None else 12)
    for m, color in ((used & (center < c), SIDES[0]), (used & (center >= c), SIDES[1])):
        dots(ax, center[m], mean[m], color)
    own = tuple(ax.plot(*line, color=color, linewidth=2.4, zorder=4, solid_capstyle="round")[0]
                for line, color in zip(((left_x, left_y), (right_x, right_y)), SIDES))
    theirs = [] if others is None else _draw_others(ax, *others, own, c, binary, rows)
    cut_line(ax, place, cut)
    ax.set_ylim(*limits(mean if binary or single else y, mean, left_y, right_y, *theirs,
                        share=binary))
    pad = 0.02 * np.ptp(x)
    lo, hi = (x.min(), x.max()) if r.kind == "time" else np.quantile(x, [0.002, 0.998])
    ax.set_xlim(min(lo, c - 0.2 * h) - pad, max(hi, c + 0.2 * h) + pad)
    ax.grid(True, axis="y")
    format_axis(ax.xaxis, r, r.key)
    format_axis(ax.yaxis, v, _measured(v, rows))
    if not jump:
        return fig, (ax, side)

    near = np.abs(x - c) < h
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
    format_axis(ax.yaxis, v, _measured(v, rows))
    format_axis(side.yaxis, v, "")
    side.set_title("Moved to the cutoff along the lines" if fitted else
                   "The rows next to the cutoff", loc="left", color=SOFT_INK)
    return fig, (ax, side)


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


def _comparable(f: Finding) -> float:
    """The effect as measured with the placebos' own window."""
    own = f.evidence.get("placebo_own", float("nan"))
    return float(own) if np.isfinite(own) else f.effect.estimate


def _placebo_panel(ax, f: Finding, what: str, v: Variable | None = None) -> None:
    """The effect among the same effects measured where nothing should happen, or among what
    else shows its size: ``evidence["beside"]`` then holds (label, title)."""
    names = {"did": "all other groups", "policy": "re-assigned at random",
             "trial": "drawn again at random"}
    label, title = f.evidence.get("beside", (names.get(f.test.design, "at other points"),
                                             f"The same {what} elsewhere"))
    among_others(ax, f.evidence.get("placebo", []), _comparable(f), label, title, v)


def among_others(
    ax, others, real: float, label: str, title: str, v: Variable | None = None,
) -> None:
    """Raincloud of what the same estimate gives elsewhere, and a line at the real one; ``v``
    is the column in which they are differences."""
    fake = np.asarray(others, dtype=float)
    fake = fake[np.isfinite(fake)]
    if fake.size:
        raincloud(ax, [fake], labels=[label], colors=[MUTED])
    else:
        ax.set_xticks([])
        ax.set_xlim(-0.5, 0.5)
        ax.text(0, real / 2, "nothing to compare with", ha="center", va="center", color=SOFT_INK)
    ax.axhline(real, color=VERMILLION, linewidth=2)
    values = np.r_[fake, real, 0.0]
    lo, hi = values.min(), values.max()
    ax.set_ylim(lo - 0.1 * (hi - lo), hi + 0.14 * (hi - lo))
    ax.annotate("this one", (0.98, real), xycoords=("axes fraction", "data"),
                xytext=(0, 4), textcoords="offset points", ha="right", va="bottom", color=INK,
                fontsize=9.5, fontweight="bold")
    ax.set_title(f"{title}{change_axis(ax.yaxis, v)}", loc="left", color=SOFT_INK)
    ax.set_ylabel("")


def _draw_did(plt, table, f: Finding):
    t = f.test
    r, v, g = table[t.running], f.evidence["values"], table[t.group]
    s, c = f.evidence["series"], t.cutoff
    note = (f"{_design(f)} · {int(s.n_treated.sum()):,} {table.rows_are} with {g.key}, "
            f"{int(s.n_control.sum()):,} others")
    fig, (ax, side) = canvas(plt, f.headline, textwrap.shorten(note, 120, placeholder=" ..."))
    base, drift = f.evidence["gap_line"]
    smooth = _smooth(s.center, s.control, s.n_control)
    after = s.start >= c
    u = s.center - c
    expected = smooth + base + drift * u
    actual = expected + f.effect.estimate * (after if t.kind == "jump" else np.clip(u, 0, None))
    share = v.kind == "binary"
    if share:
        expected, actual = np.clip(expected, 0, 1), np.clip(actual, 0, 1)
    dots(ax, s.center, s.control, MUTED, 20)
    dots(ax, s.center[~after], s.treated[~after], SIDES[0], 26)
    dots(ax, s.center[after], s.treated[after], SIDES[1], 26)
    ax.plot(s.center, smooth, color=MUTED, linewidth=2, label="all others", zorder=4)
    ax.plot(s.center[~after], actual[~after], color=SIDES[0], linewidth=2.4, zorder=4,
            label=f"{who(g)}, before")
    ax.plot(s.center[after], actual[after], color=SIDES[1], linewidth=2.4, zorder=4,
            label=f"{who(g)}, after")
    ax.plot(s.center[after], expected[after], color=SIDES[0], linewidth=1.8, dashes=(3, 2),
            zorder=4, label=f"{who(g)}, if parallel to the others")
    cut_line(ax, c, cut_words(r, t))
    ax.set_ylim(*limits(np.r_[s.treated, s.control], expected, actual, share=share))
    ax.grid(True, axis="y")
    ax.legend(loc="best", fontsize=8.5, frameon=True, framealpha=0.85, edgecolor="none",
              labelcolor=INK)
    format_axis(ax.xaxis, r, r.key)
    format_axis(ax.yaxis, v, _measured(v, table.rows_are))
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
        _placebo_panel(side, f, "bend")
    return fig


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
    if passing:
        names = ("units without it", "units with it, if they had not had it", "units with it")
        note = f"{_design(f)} · {e.n_treated} units with it for a while and {e.n_control} others"
        after &= when < end[-1]
    fig, (ax, side) = canvas(plt, f.headline, f"{note}, {e.n_periods} periods")
    ax.plot(when, path["control"], color=MUTED, linewidth=2, label=names[0])
    ax.plot(when, path["counterfactual"], color=SIDES[0], linewidth=1.8, dashes=(3, 2),
            label=names[1])
    ax.plot(when, path["treated"], color=SIDES[1], linewidth=2.4, label=names[2])
    dots(ax, when, path["treated"], SIDES[1], 26)
    ax.fill_between(when, path["counterfactual"], path["treated"], where=after, color=SIDES[1],
                    alpha=0.12, linewidth=0)
    if passing:
        ax.axvspan(first - half, end[-1] - half, color=SIDES[1], alpha=0.07, linewidth=0)
        for at in (first, end[-1]):
            cut_line(ax, at - half, "")
        state = "suspended" if p.transform == "ended" else "in force"
        above_the_plot(ax, (first + end[-1]) / 2 - half, f"{p.level or p.key} {state}")
    else:
        cut_line(ax, first - half, f"{event}, {r.show(first)}" if event else r.show(first))
    ax.grid(True, axis="y")
    ax.legend(loc="best", fontsize=8.5, frameon=True, framealpha=0.85, edgecolor="none",
              labelcolor=INK)
    format_axis(ax.xaxis, r, r.key)
    format_axis(ax.yaxis, v, name_of(v, table.rows_are))
    _placebo_panel(side, f, "effect", v)
    return fig


def _draw_waves(plt, table, f: Finding):
    """Both groups before and after, every value, and where the group would have gone."""
    t = f.test
    v, late, g = table[t.target], table[t.running], table[t.group]
    e, share = f.evidence["waves"], v.kind == "binary"
    n = e.counts
    note = (f"{_design(f)} · {int(n[1].sum()):,} {table.rows_are} with {g.key}, "
            f"{int(n[0].sum()):,} others")
    fig, (ax, side) = canvas(plt, f.headline, textwrap.shorten(note, 120, placeholder=" ..."))
    cells = [v.values[(g.values == i) & (late.values == j) & np.isfinite(v.values)]
             for i in (0, 1) for j in (0, 1)]
    colors, labels = [MUTED, MUTED, SIDES[0], SIDES[1]], ["before", "after"] * 2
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
    ax.legend(loc="best", fontsize=8.5, frameon=True, framealpha=0.85, edgecolor="none",
              labelcolor=INK)
    format_axis(ax.yaxis, v, name_of(v, table.rows_are))
    _changes_panel(side, v, e, [c.std(ddof=1) / np.sqrt(c.size) for c in cells], who(g))
    return fig


def _changes_panel(ax, v: Variable, e, errors, group: str) -> None:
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
    ax.set_title(f"Change from before to after{unit}", loc="left", color=SOFT_INK)


def _draw_trial(plt, table, f: Finding):
    """Every value under both settings; units seen under both are linked and their own
    differences shown."""
    v, c, arms = table[f.test.target], f.evidence["trial"], f.evidence["arms"]
    other = f"{arms.column} = {arms.other}" if arms.other else f"without {arms.on.key}"
    n = c.counts
    who_is = f"each {arms.block} under both settings ({c.units:,} of them)" if c.paired else (
        f"compared by {arms.whole} ({c.units:,} of them)" if arms.whole else
        f"{n[1]:,} {table.rows_are} with {arms.on.key}, {n[0]:,} {'' if arms.other else 'without'}"
        + (f"with {other}" if arms.other else ""))
    fig, (ax, side) = canvas(plt, f.headline, textwrap.shorten(
        f"{_design(f)} · {who_is}", 120, placeholder=" ..."))
    names = [textwrap.fill(other, 28), textwrap.fill(arms.on.key, 28)]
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
    format_axis(ax.yaxis, v, name_of(v, table.rows_are))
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


def _draw_counts(plt, table, f: Finding):
    t = f.test
    r = table[t.running]
    edges, z, c = f.evidence["edges"], f.evidence["counts"], t.cutoff
    n = _rows_to_count(z)
    center, width = edges[:-1] + np.diff(edges) / 2, np.diff(edges)
    h = f.effect.bandwidth
    step = step_name(float(edges[1] - edges[0]), r)
    note = f"{_design(f)} · {int(round(n.sum())):,} {table.rows_are}, counted per {step}"
    fig, (ax, side) = canvas(plt, f.headline, note)
    after = center >= c
    used = np.abs(center - c) < h
    for m, color in ((~used, MUTED), (used & ~after, SIDES[0]), (used & after, SIDES[1])):
        ax.bar(center[m], n[m], width=0.82 * width[m], color=color, alpha=0.55, linewidth=0)
    left_x, right_x = (np.linspace(*q, 50) for q in (
        (max(c - h, edges[0]), c), (c, min(c + h, edges[-1]))))
    left, right = _lines(f)
    ax.plot(left_x, _rows_to_count(_on(left, left_x - c)), color=SIDES[0], linewidth=2.4)
    ax.plot(right_x, _rows_to_count(_on(right, right_x - c)), color=SIDES[1], linewidth=2.4)
    cut_line(ax, c, cut_words(r, t))
    ax.grid(True, axis="y")
    format_axis(ax.xaxis, r, r.key)
    format_axis(ax.yaxis, None, _measured(f"number of {table.rows_are} per {step}",
                                          season=f.evidence["season"]))
    if t.kind == "jump":
        raincloud(side, [n[used & ~after], n[used & after]],
                  labels=("before", "after") if r.kind == "time" else ("below", "above"),
                  marks=[float(_rows_to_count(z)) for z in (f.effect.left, f.effect.right)],
                  bounds=(0, np.inf))
        same_scale(ax, side)
        side.set_title(f"Per {step}, near the cutoff", loc="left", color=SOFT_INK)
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
    """Placebo raincloud and sensitivity to the window; None when neither can be drawn."""
    fake = np.asarray(f.evidence.get("placebo", []), dtype=float)
    fake = fake[np.isfinite(fake)]
    widths = {m: w for m, w in sorted((f.evidence.get("widths") or {}).items()) if np.isfinite(w)}
    if fake.size < 3 and len(widths) < 2:
        return None
    plt = mpl()
    where = {"did": "other groups, same date", "policy": "policy re-assigned at random",
             "waves": "other groups, same periods", "trial": "other draws of the lot",
             "its": "other dates", "arrivals": "other dates"}.get(f.test.design, "other cutoffs")
    with plt.rc_context(STYLE):
        fig, (ax, side) = plt.subplots(1, 2, figsize=(10.4, 2.5), width_ratios=(1.5, 1))
        try:
            fig.subplots_adjust(left=0.085, right=0.985, bottom=0.2, top=0.8, wspace=0.24)
            e = f.effect
            if fake.size:
                raincloud(ax, [fake], labels=[""], colors=[MUTED], orientation="horizontal")
            else:
                ax.set_yticks([])
            real = _comparable(f)
            ax.axvline(real, color=VERMILLION, linewidth=2)
            ax.axvline(0, color=AXIS, linewidth=1)
            ax.annotate("this effect", (real, 1.0), xycoords=("data", "axes fraction"),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                        fontsize=9, color=INK, fontweight="bold")
            v = table[f.test.target] if f.test.kind == "jump" and f.test.target in table else None
            unit = change_axis(ax.xaxis, v)
            ax.set_title(f"Same estimate at {fake.size} {where}{unit}", loc="left",
                         color=SOFT_INK, pad=16)
            m = np.array(list(widths))
            w = np.array(list(widths.values()))
            for i, (a, b) in enumerate(zip(m, w)):
                color = VERMILLION if a == 1.0 else MUTED
                side.plot([b], [i], marker="o", markersize=8, color=color,
                          markeredgecolor="white", markeredgewidth=1.2)
            side.plot(e.ci, [list(m).index(1.0)] * 2 if 1.0 in widths else [0, 0],
                      color=VERMILLION, linewidth=2, zorder=1)
            side.axvline(0, color=AXIS, linewidth=1)
            side.set_yticks(range(m.size), [f"{100 * a:.0f}%" for a in m])
            side.set_ylim(-0.6, m.size - 0.4)
            side.grid(True, axis="x")
            change_axis(side.xaxis, v)
            side.set_title("Same estimate with other window widths", loc="left", color=SOFT_INK,
                           pad=16)
            return store(fig, out_dir, stem)
        finally:
            plt.close(fig)


__all__ = ["among_others", "break_figure", "canvas", "column", "format_axis", "lead_figure",
           "limits", "store", "support_figure"]
