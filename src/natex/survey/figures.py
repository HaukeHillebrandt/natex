"""What every method shows: one function per family, drawn from what the family prepared.

A family leaves the arrays behind its verdict in ``artifacts``; nothing is read,
scanned or fitted again here. Each function yields a caption, which says what is to be
seen, and the files. The page shows the first figure of a family large.

Figures are presentation: when one cannot be drawn, the verdict stands and the reason
is reported. matplotlib is an optional extra, looked for once per survey.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from natex.report import figures as report_figures
from natex.report.raincloud import raincloud_plot
from natex.report.style import FigurePaths
from natex.sweep.columns import Variable
from natex.sweep.figures import break_figure, lead_figure
from natex.words import any_of, number_or_dash

__all__ = ["NO_MPL_REASON", "missing_matplotlib_reason", "render_family_figures"]

NO_MPL_REASON = 'no figure: matplotlib not installed (pip install "natex-discovery[plot]")'
MOST = 3  # designs, cutoffs or thresholds drawn per family; the tables list all of them

# LinAlgError and ImportError cover degenerate fits and a broken matplotlib, OSError a
# folder that cannot be written; anything else is a bug and must surface
_FIGURE_EXCEPTIONS = (
    ValueError, TypeError, KeyError, IndexError, RuntimeError,
    OSError, ImportError, np.linalg.LinAlgError,
)

Drawn = Iterator[tuple[str, FigurePaths]]


def missing_matplotlib_reason() -> str | None:
    """:data:`NO_MPL_REASON` when matplotlib cannot be imported, else None."""
    return None if find_spec("matplotlib") is not None else NO_MPL_REASON


def render_family_figures(
    name: str, artifacts: dict, out_dir: str | Path
) -> tuple[dict[str, str], str | None]:
    """Draw one family's figures: ({caption: path below ``out_dir``}, why there is none).

    Figures drawn before one fails are kept, and the reason says what went wrong.
    """
    if name not in _DRAW:
        raise ValueError(f"unknown family {name!r}; known: {sorted(_DRAW)}")
    figures: dict[str, str] = {}
    before = _open_figures()
    try:
        for caption, paths in _DRAW[name](artifacts, Path(out_dir) / "figures"):
            while caption in figures:
                caption += " (another one)"
            figures[caption] = f"figures/{paths.png.name}"
    except _FIGURE_EXCEPTIONS as exc:  # presentation only, see the module docstring
        for half_done in _open_figures() - before:
            sys.modules["matplotlib.pyplot"].close(half_done)
        return figures, f"figure rendering failed: {exc}"
    return figures, None if figures else f"no figure: nothing to draw for the {name} family"


def _open_figures() -> set[int]:
    plt = sys.modules.get("matplotlib.pyplot")
    return set() if plt is None else set(plt.get_fignums())


def _column(name: str, values, scale: str = "linear") -> Variable:
    """A named column as the figures of the search take it; yes/no columns become shares."""
    x = np.asarray(values, dtype=float)
    flag = scale == "linear" and set(np.unique(x[np.isfinite(x)])) <= {0.0, 1.0}
    return Variable(name, name, "binary" if flag else "numeric", x,
                    transform="log10" if scale == "log10" else "flag" if flag else "identity")


# ---------------------------------------------------------------------------------------
# one function per family
# ---------------------------------------------------------------------------------------


def _rdd(art: dict, folder: Path) -> Drawn:
    """What the cutoff does to an outcome, and how it moves the treatment."""
    designs = art.get("designs", [])
    usable = [d for d in designs if d["status"] in ("credible", "design")]
    for i, d in enumerate((usable or designs[:1])[:MOST], 1):
        one = d["running_scale"] != "distance"
        name = d["running"][0] if one else f"distance to the boundary in {any_of(d['running'])}"
        r = _column(name, d["running_values"], d["running_scale"] if one else "distance")
        cut = d["where"].split(" = ")[-1] if one else "boundary"
        same = dict(cutoff=d["cutoff"], cut=cut, method="Regression discontinuity")
        o = min(d["outcomes"], key=lambda o: (not o["moved"], o["p_corrected"]), default=None)
        if o is not None:
            step = "jump" if o["effect"] > 0 else "drop"
            title = (f"A {step} in {o['name']} at {d['where']}" if o["moved"] else
                     f"No clear change in {o['name']} at {d['where']}")
            yield title, break_figure(
                r, _column(o["name"], o["values"]), folder, f"rdd_{i}", width=o["bandwidth"],
                lines=o["lines"], title=title, **same)
        title = f"How {d['treatment']} changes at {d['where']}"
        yield title, break_figure(
            r, _column(d["treatment"], d["treatment_values"]), folder, f"rdd_{i}_treatment",
            width=d["treatment_bandwidth"], lines=d["treatment_lines"], title=title, **same)


def _did(art: dict, folder: Path) -> Drawn:
    """The paths of both groups, and how much every single unit changed."""
    for i, lead in enumerate(art.get("leads", [])[:MOST], 1):
        f = lead["finding"]
        yield f.headline, lead_figure(lead["table"], f, folder, f"did_{i}")
        units = lead.get("unit_effects")
        if units is None:
            continue
        treated = np.asarray(units["treated"], dtype=bool)
        change = np.asarray(units["effect"], dtype=float)
        title = f"The change in {lead['outcome']} of every single {lead['unit'] or 'unit'}"
        yield title, raincloud_plot(
            [change[~treated], change[treated]], labels=["others", "with the policy"],
            out_dir=folder, stem=f"did_{i}_units", title=title, xlabel="change after the date",
            mark=(0.0, "no change"))


def _kink(art: dict, folder: Path) -> Drawn:
    for i, item in enumerate(art.get("cutoffs", [])[:MOST], 1):
        f, stem = item.get("finding"), f"kink_{i}"
        if f is not None:
            yield f.headline, lead_figure(item["table"], f, folder, stem)
            continue
        at = number_or_dash(item["cutoff"])
        yield (f"No clear change in {item['outcome']} at {item['column']} = {at}",
               report_figures.kink_fit_plot(
                   item["running"], item["outcome_values"], item["cutoff"], item["bandwidth"],
                   folder / stem, estimate=item["estimate"], cutoff_label=at,
                   names=(item["column"], item["outcome"])))


def _iv(art: dict, folder: Path) -> Drawn:
    """The instrument against treatment and outcome, and against everything else."""
    title = f"What {any_of(art['instruments'])} does to {art['treatment']} and to {art['outcome']}"
    yield title, report_figures.instrument_plot(
        art["first_stage"], art["reduced_form"], xlabel=art["xlabel"], title=title,
        out_dir=folder, stem="iv_1")
    moved = art.get("moved", [])
    if len(moved) > 2:
        names = [m["name"] if m["role"] in ("treatment", "outcome", "not moved") else
                 f"{m['name']} (should not move)" for m in moved]
        yield "Which columns move with the instrument", report_figures.effect_forest(
            names, *([m[k] for m in moved] for k in ("r", "low", "high")),
            out_dir=folder, stem="iv_1_columns", title="Which columns move with the instrument",
            xlabel="correlation with the instrument, 95% interval")


def _sc(art: dict, folder: Path) -> Drawn:
    yield "Gap to the synthetic control", report_figures.pretrend_plot(
        art["times"], art["gaps"], art["t0"], out_dir=folder, stem="sc_1",
        ylabel="treated minus synthetic control")


def _bunching(art: dict, folder: Path) -> Drawn:
    for i, item in enumerate(art.get("thresholds", [])[:MOST], 1):
        yield (f"Rows around {item['column']} = {number_or_dash(item['threshold'])}",
               report_figures.bunching_hist(
                   item["values"], item["threshold"], out_dir=folder, p_value=item["p_value"],
                   name=item["column"], stem=f"bunching_{i}"))


def _dee(art: dict, folder: Path) -> Drawn:
    """The effects of all local experiments at once."""
    tau = np.asarray(art["tau"], dtype=float)
    if np.isfinite(tau).sum():
        title = "Effects of the local experiments"
        yield title, raincloud_plot([tau], labels=["experiments"], out_dir=folder, stem="dee_1",
                                    title=title, xlabel="effect", mark=(0.0, "no effect"))


_DRAW: dict[str, Callable[[dict, Path], Drawn]] = {
    "rdd": _rdd, "did": _did, "kink": _kink, "iv": _iv, "sc": _sc, "bunching": _bunching,
    "dee": _dee,
}
