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
from natex.survey.drawings import check_figure, gap_figure, map_figure, mix_figure, pile_figure
from natex.sweep.columns import Variable
from natex.sweep.figures import break_figure, column, lead_figure
from natex.words import any_of, number_or_dash

__all__ = ["NO_MPL_REASON", "missing_matplotlib_reason", "render_family_figures"]

NO_MPL_REASON = 'no figure: matplotlib not installed (pip install "natex-discovery[plot]")'
MOST = 3  # designs, cutoffs or thresholds drawn per family; the tables list all of them
FROM_BOUNDARY = "distance to the boundary (standard deviations)"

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


# ---------------------------------------------------------------------------------------
# one function per family
# ---------------------------------------------------------------------------------------


def _across(d: dict) -> tuple[Variable, float, str, float]:
    """The axis on which a design is drawn, the cutoff on it, its label, and how far one step of
    ``running_values`` goes there.

    That is the running variable. For a slanted boundary in two variables it is the score that
    the design is named after ("reading + 0.91 x maths = 117"), else the distance from it.
    """
    x, c, scale = np.asarray(d["running_values"], dtype=float), d["cutoff"], d["running_scale"]
    if scale != "distance":
        return column(d["running"][0], x, scale), c, d["where"].split(" = ")[-1], 1.0
    score, _, cut = d["where"].split(", near ")[0].rpartition(" = ")
    if d.get("line") is None or score in d["running"]:
        return column(FROM_BOUNDARY, x - c, "distance"), 0.0, "boundary", 1.0
    normal, sd = (np.asarray(d["line"][k], dtype=float) for k in ("normal", "scale"))
    unit = float((sd / normal)[np.abs(normal).argmax()])
    at = unit * float(normal / sd @ d["line"]["center"])
    return column(score, at + unit * (x - c), "distance"), at, cut, unit


def _per(unit: float, lines) -> list | None:
    """((level at the cutoff, slope) below, the same above) for an axis with other units."""
    return None if lines is None else [(level, slope / unit) for level, slope in lines]


def _rdd(art: dict, folder: Path) -> Drawn:
    """What the cutoff does to an outcome, and how it moves the treatment."""
    designs = art.get("designs", [])
    usable = [d for d in designs if d["status"] in ("credible", "design")]
    for i, d in enumerate((usable or designs[:1])[:MOST], 1):
        r, cutoff, cut, unit = _across(d)
        same = dict(cutoff=cutoff, cut=cut, method="Regression discontinuity")
        o = min(d["outcomes"], key=lambda o: (not o["moved"], o["p_corrected"]), default=None)
        if o is not None:
            step = "jump" if o["effect"] > 0 else "drop"
            title = (f"A {step} in {o['name']} at {d['where']}" if o["moved"] else
                     f"No clear change in {o['name']} at {d['where']}")
            yield title, break_figure(
                r, column(o["name"], o["values"]), folder, f"rdd_{i}", title=title,
                width=unit * o["bandwidth"], lines=_per(unit, o["lines"]), **same)
        title = f"How {d['treatment']} changes at {d['where']}"
        yield title, break_figure(
            r, column(d["treatment"], d["treatment_values"]), folder, f"rdd_{i}_treatment",
            title=title, width=unit * d["treatment_bandwidth"],
            lines=_per(unit, d["treatment_lines"]), **same)
        if d.get("line") is not None:
            title = f"Where {d['treatment']} changes: {d['where']}"
            yield title, map_figure(d, folder, f"rdd_{i}_map", title)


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
    """The treated units against their mix, among units that were treated only on paper."""
    for i, lead in enumerate(art.get("leads", [])[:MOST], 1):
        if np.unique(lead["dates"]).size == 1:
            title = lead["headline"] if lead["moved"] else (
                f"No clear change in {lead['outcome']} once {lead['row']['policy']} starts")
            yield title, mix_figure({**lead, "headline": title}, folder, f"sc_{i}")
        title = f"The gap in {lead['outcome']} between the treated and their mix of others"
        yield title, gap_figure(lead, folder, f"sc_{i}_gap", title)
        units = lead["unit_effects"]
        treated = np.asarray(units["treated"], dtype=bool)
        if treated.sum() > 2:
            effect = np.asarray(units["effect"], dtype=float)
            title = f"The gap in {lead['outcome']} of every single {lead['unit']}"
            yield title, raincloud_plot(
                [effect[~treated], effect[treated]], labels=["others", "treated"],
                out_dir=folder, stem=f"sc_{i}_units", title=title, xlabel="gap after the start",
                mark=(0.0, "no gap"))


def _bunching(art: dict, folder: Path) -> Drawn:
    """The rows counted around each threshold, and the jump in their number if there is one."""
    for i, item in enumerate(art.get("thresholds", [])[:MOST], 1):
        r, f = item["table"][item["column"]], item["finding"]
        at = r.show(item["threshold"]) if r.transform == "date" else (
            f"{item['column']} = {number_or_dash(item['threshold'])}")
        if f is not None:
            yield f.headline, lead_figure(item["table"], f, folder, f"bunching_{i}_jump")
        if np.size(item["observed"]):
            title = (f"Rows pile up at {at}" if item["p_value"] <= 0.05 else
                     f"No clear pile of rows at {at}")
            yield title, pile_figure(item, folder, f"bunching_{i}", title)


def _dee(art: dict, folder: Path) -> Drawn:
    """At every place: rows alike compared, and what the jump there shows."""
    if np.isfinite(np.asarray(art.get("tau", []), dtype=float)).sum():
        title = (f"What {art['treatment']} does to {art['outcome']}: "
                 "the plain comparison and its correction")
        yield title, check_figure(art, folder, "dee_1", title)


_DRAW: dict[str, Callable[[dict, Path], Drawn]] = {
    "rdd": _rdd, "did": _did, "kink": _kink, "iv": _iv, "sc": _sc, "bunching": _bunching,
    "dee": _dee,
}
