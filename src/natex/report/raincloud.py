"""Raincloud plots: cloud (density), box (quartiles) and rain (every observation).

A bar with an error bar hides how much two groups overlap, whether one of them
is lopsided and how many observations there are; a raincloud shows all three
(Allen et al. 2019). Used wherever natex compares distributions: outcomes on two
sides of a cutoff, a group before and after a date, an effect among its placebos.

Jitter is a fixed low-discrepancy sequence, so figures are reproducible without
a random number generator. Values are drawn as they are: only when a group has
more than ``max_rain`` rows is the rain thinned, evenly over its quantiles.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from natex.report.figures import _RC, OKABE_ITO, FigurePaths, _mpl, _save

BLUE, VERMILLION = OKABE_ITO[0], OKABE_ITO[3]
INK, SOFT_INK, AXIS, GRID = "#191919", "#666666", "#c2c2c2", "#e7e7e7"
MUTED = "#8a8a8a"  # context marks that carry no identity
STYLE = {
    **_RC,
    "axes.edgecolor": AXIS, "axes.labelcolor": SOFT_INK, "axes.linewidth": 0.8,
    "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": SOFT_INK,
    "ytick.labelcolor": SOFT_INK, "text.color": INK, "axes.titlecolor": INK,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10,
}
_GOLDEN = 0.6180339887498949


def rain_offsets(n: int) -> np.ndarray:
    """``n`` well-spread offsets in [0, 1]: neighbours in value land far apart."""
    return (0.5 + _GOLDEN * np.arange(n)) % 1.0


def thin(x: np.ndarray, most: int) -> np.ndarray:
    """At most ``most`` of the sorted values, evenly spaced over the quantiles."""
    x = np.sort(x)
    if x.size <= most:
        return x
    return x[np.linspace(0, x.size - 1, most).round().astype(int)]


def half_density(
    x: np.ndarray, points: int = 200, bounds: tuple[float, float] = (-np.inf, np.inf)
) -> tuple[np.ndarray, np.ndarray] | None:
    """Gaussian kernel density, or None when there is too little to smooth.

    ``bounds`` are values the quantity cannot leave (0 and 1 for a share); the
    curve stops there.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 8 or np.unique(x).size < 5:
        return None
    iqr = float(np.subtract(*np.percentile(x, [75, 25]))) / 1.349
    sd = float(x.std(ddof=1))
    h = 0.9 * min(s for s in (iqr, sd) if s > 0) * x.size ** (-0.2)
    grid = np.linspace(x.min() - 2 * h, x.max() + 2 * h, points)
    lo = max(x.min() - 0.2 * np.ptp(x), bounds[0])
    hi = min(x.max() + 0.2 * np.ptp(x), bounds[1])
    grid = np.linspace(max(grid[0], lo), min(grid[-1], hi), points)
    z = (grid[:, None] - thin(x, 4000)[None, :]) / h
    return grid, np.exp(-0.5 * z**2).mean(axis=1) / (h * np.sqrt(2 * np.pi))


def raincloud(
    ax,
    groups: Sequence[np.ndarray],
    *,
    labels: Sequence[str],
    colors: Sequence[str] | None = None,
    orientation: str = "vertical",
    max_rain: int = 400,
    marks: Sequence[float] | None = None,
    bounds: tuple[float, float] = (-np.inf, np.inf),
) -> None:
    """Draw one raincloud per group on ``ax``.

    ``orientation`` is the direction of the value axis. ``marks`` puts a diamond
    at one value per group (a fitted level, say) instead of the default mean.
    ``bounds`` are limits the values cannot cross; clouds end there.
    """
    colors = [BLUE, VERMILLION, *OKABE_ITO[2:3]] if colors is None else list(colors)
    up = orientation == "vertical"
    clean = [np.asarray(g, dtype=float)[np.isfinite(np.asarray(g, dtype=float))] for g in groups]
    clouds = [half_density(g, bounds=bounds) for g in clean]
    peak = max((c[1].max() for c in clouds if c is not None), default=1.0)

    def pair(value, place):
        return (place, value) if up else (value, place)

    for i, (g, cloud) in enumerate(zip(clean, clouds)):
        color = colors[i % len(colors)]
        if g.size == 0:
            continue
        if cloud is not None:
            grid, d = cloud
            edge = i + 0.08 + 0.36 * d / peak
            fill = ax.fill_betweenx if up else ax.fill_between
            fill(grid, i + 0.08, edge, color=color, alpha=0.28, linewidth=0)
            ax.plot(*pair(grid, edge), color=color, linewidth=1.2)
        rain = thin(g, max_rain)
        ax.scatter(*pair(rain, i - 0.12 - 0.26 * rain_offsets(rain.size)), s=9, color=color,
                   alpha=float(np.clip(12 / np.sqrt(rain.size), 0.25, 0.75)), linewidths=0)
        q1, q2, q3 = np.percentile(g, [25, 50, 75])
        reach = 1.5 * (q3 - q1)
        inside = g[(g >= q1 - reach) & (g <= q3 + reach)]
        ax.plot(*pair(np.array([inside.min(), inside.max()]), np.array([i, i])), color=color,
                linewidth=1.2, solid_capstyle="round")
        ax.plot(*pair(np.array([q1, q3]), np.array([i, i])), color=color, linewidth=6,
                solid_capstyle="round")
        ax.plot(*pair([q2], [i]), marker="_" if up else "|", color="white", markersize=6,
                markeredgewidth=1.6)
        m = float(g.mean()) if marks is None else float(marks[i])
        if np.isfinite(m):
            ax.plot(*pair([m], [i]), marker="D", color=color, markersize=7,
                    markeredgecolor="white", markeredgewidth=1.4, zorder=5)
    axis = ax.xaxis if up else ax.yaxis
    axis.set_ticks(range(len(clean)), list(labels))
    axis.set_tick_params(length=0)
    limits = ax.set_xlim if up else ax.set_ylim
    limits(-0.5, len(clean) - 0.5)
    ax.grid(axis="y" if up else "x")


def raincloud_plot(
    groups: Sequence[np.ndarray],
    *,
    labels: Sequence[str],
    out_dir: str | Path,
    stem: str = "raincloud",
    colors: Sequence[str] | None = None,
    xlabel: str = "",
    title: str = "",
    mark: tuple[float, str] | None = None,
    max_rain: int = 400,
) -> FigurePaths:
    """Horizontal rainclouds as a figure of their own; ``mark`` = (value, name) to compare."""
    if not any(np.isfinite(np.asarray(g, dtype=float)).any() for g in groups):
        raise ValueError("no finite values to draw")
    plt = _mpl()
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7.2, 1.2 + 1.05 * len(groups)))
        try:
            raincloud(ax, groups, labels=labels, colors=colors, orientation="horizontal",
                      max_rain=max_rain)
            if mark is not None and np.isfinite(mark[0]):
                ax.axvline(mark[0], color=SOFT_INK, linewidth=1.5, dashes=(4, 2.7))
                ax.annotate(mark[1], (mark[0], 1.0), xycoords=("data", "axes fraction"),
                            xytext=(0, 4), textcoords="offset points", ha="center",
                            va="bottom", color=INK, fontsize=9)
            ax.set_xlabel(xlabel)
            ax.set_title(title, loc="left", fontweight="bold", pad=22 if mark else 10)
            return _save(fig, out_dir, stem)
        finally:
            plt.close(fig)
