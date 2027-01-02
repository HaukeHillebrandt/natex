"""One look for all natex figures.

Colours are Okabe and Ito's, which readers with a colour vision deficiency can
tell apart. Blue is always "before" or "below", vermillion "after" or "above",
grey is context. Text never carries the colour of a series.

matplotlib is an optional extra: importing this module works without it, and
:func:`mpl` names the extra when it is missing.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

OKABE_ITO = (
    "#0072B2", "#E69F00", "#009E73", "#D55E00",
    "#CC79A7", "#56B4E9", "#F0E442", "#000000",
)
BLUE, VERMILLION = OKABE_ITO[0], OKABE_ITO[3]
SIDES = (BLUE, VERMILLION)  # before / after, below / above
INK, SOFT_INK, AXIS, GRID = "#191919", "#666666", "#c2c2c2", "#e7e7e7"
MUTED = "#8a8a8a"  # context marks that carry no identity
STYLE = {
    # rc_context takes the cycle as a string, so no matplotlib is needed here
    "axes.prop_cycle": f"cycler('color', {list(OKABE_ITO)})",
    "font.family": "DejaVu Sans",  # digits of equal width
    "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight",
    "axes.edgecolor": AXIS, "axes.labelcolor": SOFT_INK, "axes.linewidth": 0.8,
    "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": SOFT_INK,
    "ytick.labelcolor": SOFT_INK, "text.color": INK, "axes.titlecolor": INK,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10,
    "legend.frameon": False, "legend.fontsize": 8.5, "legend.labelcolor": INK,
}


@dataclass(frozen=True)
class FigurePaths:
    png: Path
    pdf: Path


def mpl():
    """pyplot, imported when a figure is drawn and not before."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            'figures require the plot extra: pip install "natex-discovery[plot]"') from exc
    return plt


def save(fig, out_dir: str | Path, stem: str, dpi: int = 150, bbox: str | None = "tight"
         ) -> FigurePaths:
    """Write ``<stem>.png`` and ``<stem>.pdf`` into ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    png, pdf = out / f"{stem}.png", out / f"{stem}.pdf"
    fig.savefig(png, dpi=dpi, bbox_inches=bbox)
    fig.savefig(pdf, bbox_inches=bbox)
    return FigurePaths(png=png, pdf=pdf)


def cut_line(ax, at: float, text: str, horizontal: bool = False) -> None:
    """The place where something may change: dashed, named above the plot."""
    if horizontal:
        ax.axhline(at, color=SOFT_INK, linewidth=1.5, dashes=(4, 2.7), zorder=1)
        return
    ax.axvline(at, color=SOFT_INK, linewidth=1.5, dashes=(4, 2.7), zorder=1)
    above_the_plot(ax, at, text)


def above_the_plot(ax, at: float, text: str) -> None:
    ax.annotate(text, (at, 1.0), xycoords=("data", "axes fraction"), xytext=(0, 5),
                textcoords="offset points", ha="center", va="bottom", color=INK, fontsize=9.5,
                fontweight="bold")


def dots(ax, x, y, color: str, size=30) -> None:
    ax.scatter(x, y, s=size, color=color, edgecolors="white", linewidths=1.0, zorder=3)
