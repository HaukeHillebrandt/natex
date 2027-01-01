"""Figures of the single methods and of the paper bundle (``plot`` extra).

Everything here draws numbers that discover, validate and estimate have already
computed. Where two distributions are compared, before and after or below and
above, a raincloud shows every value next to the summary. Missing numbers appear
as a dash, never as "nan" and never as zero.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from natex.jsonutil import jsonable
from natex.report.bundle import best_config
from natex.report.paper import _candidate_label, _full, _subset
from natex.report.raincloud import raincloud
from natex.report.style import (
    AXIS,
    INK,
    MUTED,
    OKABE_ITO,
    SIDES,
    SOFT_INK,
    STYLE,
    VERMILLION,
    FigurePaths,
    cut_line,
    dots,
)
from natex.report.style import mpl as _mpl
from natex.report.style import save as _save
from natex.words import number_or_dash, tick_text

if TYPE_CHECKING:
    from natex.data.spec import Dataset
    from natex.did.panel import CategoricalPanel
    from natex.did.suddds import DiDDiscovery
    from natex.kink.estimate import KinkEstimate
    from natex.rdd.lord3 import LoRD3Result
    from natex.report.bundle import ResultsBundle

__all__ = [
    "FigurePaths",
    "OKABE_ITO",
    "bunching_hist",
    "density_hist",
    "did_figures",
    "discovery_scatter",
    "effect_forest",
    "instrument_plot",
    "kink_fit_plot",
    "pretrend_plot",
    "rdd_figures",
]


def _title(ax, text: str, pad: float = 10) -> None:
    ax.set_title(text, loc="left", fontsize=11, fontweight="bold", pad=pad)


def _numbers(axis, values: np.ndarray | None = None) -> None:
    """Ticks a person would write: 2012, 45,000, 1.2 million; whole for whole values."""
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    if values is not None and values.size and np.array_equal(values, np.round(values)):
        axis.set_major_locator(MaxNLocator(nbins=7, integer=True))
    axis.set_major_formatter(FuncFormatter(lambda x, _: tick_text(x)))


# ---------------------------------------------------------------------------
# the figures
# ---------------------------------------------------------------------------


def discovery_scatter(
    Z,
    llr,
    *,
    top_centers=None,
    top_normals=None,
    names=None,
    out_dir: str | Path,
    stem: str = "discovery_scatter",
) -> FigurePaths:
    """How strong the evidence for a jump in the treatment is at every place looked at.

    ``Z`` is (n, d>=1), ``llr`` (n,). With one variable the evidence is the height;
    with more, the first two are the axes and darker means stronger. The clearest
    places are marked, with arrows for the direction in which the treatment changes.
    Places without a finite value are dropped, never set to zero.
    """
    plt = _mpl()
    Z = np.asarray(Z, dtype=float)
    if Z.ndim == 1:
        Z = Z[:, None]
    llr = np.asarray(llr, dtype=float).ravel()
    if Z.shape[0] != llr.size:
        raise ValueError(f"Z has {Z.shape[0]} rows but llr has {llr.size} entries")
    keep = np.isfinite(llr)
    Zk, lk = Z[keep], llr[keep]
    tc = None if top_centers is None else np.atleast_2d(np.asarray(top_centers, dtype=float))
    tn = None if top_normals is None else np.atleast_2d(np.asarray(top_normals, dtype=float))
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6.8, 4.2))
        try:
            pad = 10.0
            if Z.shape[1] == 1:
                dots(ax, Zk[:, 0], lk, MUTED, 22)
                if tc is not None and tc.size:
                    cut_line(ax, tc[0, 0], _full(float(tc[0, 0])))
                    near = np.isin(Zk[:, 0], tc[:, 0])
                    dots(ax, Zk[near, 0], lk[near], VERMILLION, 40)
                    pad = 22.0
                ax.grid(axis="y")
                ax.set_xlabel(names[0] if names else "forcing")
                ax.set_ylabel("evidence (log-likelihood ratio)")
            else:
                sc = ax.scatter(Zk[:, 0], Zk[:, 1], c=lk, cmap="Blues", s=26,
                                edgecolors=AXIS, linewidths=0.4)
                if lk.size:
                    bar = fig.colorbar(sc, ax=ax, label="evidence (log-likelihood ratio)")
                    bar.outline.set_visible(False)
                if tc is not None and tc.size:
                    ax.scatter(tc[:, 0], tc[:, 1], marker="*", s=190, color=VERMILLION,
                               edgecolor="white", linewidths=1.0, zorder=3,
                               label="clearest places")
                    span = max(_ptp(Zk[:, 0]), _ptp(Zk[:, 1]), 1e-12)
                    for c, v in zip(tc, [] if tn is None else tn, strict=False):
                        v2 = np.asarray(v[:2], dtype=float)
                        norm = float(np.hypot(v2[0], v2[1]))
                        if not np.isfinite(norm) or norm <= 0:
                            continue
                        v2 = v2 / norm * 0.1 * span
                        ax.annotate(
                            "", xy=(c[0] + v2[0], c[1] + v2[1]), xytext=(c[0], c[1]),
                            arrowprops={"arrowstyle": "->", "color": VERMILLION, "lw": 1.6},
                        )
                    ax.legend(loc="best")
                ax.set_xlabel(names[0] if names else "z0")
                ax.set_ylabel(names[1] if names is not None and len(names) > 1 else "z1")
                _numbers(ax.yaxis)
            _numbers(ax.xaxis)
            _title(ax, "Where the treatment changes abruptly", pad)
            return _save(fig, out_dir, stem)
        finally:
            plt.close(fig)


def _ptp(a: np.ndarray) -> float:
    return float(np.ptp(a)) if a.size else 1.0


def _edges_at(v: np.ndarray, cut: float, n_bins: int) -> np.ndarray:
    """Equal bins with an edge exactly at ``cut``, so that no bar straddles it."""
    if not v.size:
        return cut + np.linspace(-1.0, 1.0, n_bins + 1)
    lo, hi = min(float(v.min()), cut), max(float(v.max()), cut)
    width = (hi - lo) / n_bins if hi > lo else 1.0
    return cut + width * np.arange(-int(np.ceil((cut - lo) / width - 1e-9)),
                                   int(np.floor((hi - cut) / width + 1e-9)) + 2)


def _two_sided_hist(v, cut: float, *, sides: tuple[str, str], where: str, xlabel: str,
                    title: str, p_value, note: str, n_bins: int, out_dir, stem) -> FigurePaths:
    plt = _mpl()
    v = np.asarray(v, dtype=float).ravel()
    v = v[np.isfinite(v)]
    edges = _edges_at(v, cut, n_bins)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6.8, 4.2))
        try:
            for part, color, name in zip((v[v < cut], v[v >= cut]), SIDES, sides):
                ax.hist(part, bins=edges, color=color, alpha=0.6, rwidth=0.86, label=name)
            cut_line(ax, cut, where)
            ax.grid(axis="y")
            _title(ax, title if p_value is None else f"{title} (p = {number_or_dash(p_value)})", 24)
            ax.set_xlabel(xlabel)
            ax.set_ylabel("number of rows")
            ax.legend(loc="best")
            _numbers(ax.xaxis)
            fig.text(0.02, -0.03, note, fontsize=8, color=SOFT_INK, va="top")
            return _save(fig, out_dir, stem)
        finally:
            plt.close(fig)


def density_hist(
    s,
    *,
    out_dir: str | Path,
    cutoff: float = 0.0,
    n_bins: int = 20,
    p_value=None,
    stem: str = "density_hist",
) -> FigurePaths:
    """Rows by their distance to the discovered boundary, split at the boundary.

    Audit item 6: the density test is valid only for the frozen geometry. It does
    not account for the search that selected the boundary, and the figure says so.
    """
    return _two_sided_hist(
        s, float(cutoff), sides=("below", "above"), where="boundary",
        xlabel="distance to the boundary", title="Do rows pile up on one side?",
        p_value=p_value, n_bins=n_bins, out_dir=out_dir, stem=stem,
        note="The test takes the boundary as given; the search for it is not accounted for "
             "(audit item 6).")


def bunching_hist(
    values,
    threshold: float,
    *,
    out_dir: str | Path,
    n_bins: int = 20,
    p_value=None,
    name: str | None = None,
    stem: str = "bunching_hist",
) -> FigurePaths:
    """Rows by value, split at a threshold that was declared and not searched."""
    at = _full(float(threshold))
    return _two_sided_hist(
        values, float(threshold), sides=("below", "at or above"), where=at,
        xlabel=name if name else "value", title=f"Do rows pile up at {at}?", p_value=p_value,
        n_bins=n_bins, out_dir=out_dir, stem=stem,
        note="Split at the declared threshold, which was not searched for.")


def pretrend_plot(
    times,
    gaps,
    t0,
    *,
    n=None,
    out_dir: str | Path,
    stem: str = "pretrend",
    ylabel: str | None = None,
) -> FigurePaths:
    """Gap between treated and comparison per period, and rainclouds of before and after.

    Dots grow with the number of rows ``n`` behind them. A valid design has gaps that
    scatter around one level before ``t0``.
    """
    plt = _mpl()
    times = np.asarray(times, dtype=float).ravel()
    gaps = np.asarray(gaps, dtype=float).ravel()
    if times.size != gaps.size:
        raise ValueError(f"times has {times.size} entries but gaps has {gaps.size}")
    t0 = float(t0)
    sizes = np.full(times.size, 34.0)
    if n is not None and times.size:
        n_arr = np.asarray(n, dtype=float).ravel()
        sizes = 18.0 + 60.0 * n_arr / max(float(np.nanmax(n_arr)), 1.0)
    after = times >= t0
    with plt.rc_context(STYLE):
        fig, (ax, side) = plt.subplots(1, 2, figsize=(8.6, 4.2), width_ratios=(2.4, 1),
                                       sharey=True)
        try:
            ax.axhline(0.0, color=AXIS, linewidth=1.0)
            order = np.argsort(times, kind="stable")
            ax.plot(times[order], gaps[order], color=AXIS, linewidth=1.4, zorder=2)
            for m, color in ((~after, SIDES[0]), (after, SIDES[1])):
                dots(ax, times[m], gaps[m], color, sizes[m])
            cut_line(ax, t0, _full(t0, clock=True))
            ax.set_xlabel("period")
            ax.set_ylabel(ylabel if ylabel is not None else "gap between treated and comparison")
            ax.grid(axis="y")
            _numbers(ax.xaxis, times)
            _numbers(ax.yaxis)
            _title(ax, "Gap per period", 24)
            side.axhline(0.0, color=AXIS, linewidth=1.0)
            raincloud(side, [gaps[~after], gaps[after]], labels=("before", "after"))
            _title(side, "All periods", 24)
            fig.subplots_adjust(wspace=0.08)
            return _save(fig, out_dir, stem)
        finally:
            plt.close(fig)


def effect_forest(
    labels,
    tau,
    lo,
    hi,
    *,
    out_dir: str | Path,
    stem: str = "effect_forest",
    xlabel: str = "effect with 95% interval",
    title: str = "Estimates",
) -> FigurePaths:
    """Estimates with their intervals and a line at zero.

    Without a finite interval the dot stands alone; no interval is made up. There is no
    pooled row: estimates from the same rows are not independent.
    """
    plt = _mpl()
    labels = [str(x) for x in labels]
    tau, lo, hi = (np.asarray(a, dtype=float).ravel() for a in (tau, lo, hi))
    if not (len(labels) == tau.size == lo.size == hi.size):
        raise ValueError(
            f"labels/tau/lo/hi lengths differ: "
            f"{len(labels)}/{tau.size}/{lo.size}/{hi.size}"
        )
    rows = list(zip(labels, tau, lo, hi, strict=True))
    k = len(rows)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6.8, 1.2 + 0.45 * max(k, 1)))
        try:
            ax.axvline(0.0, color=SOFT_INK, linewidth=1.0)
            for i, (_label, t, lo_i, hi_i) in enumerate(rows):
                y = k - 1 - i  # first row on top
                if np.isfinite(lo_i) and np.isfinite(hi_i):
                    ax.plot([lo_i, hi_i], [y, y], color=SIDES[0], linewidth=2, zorder=2,
                            solid_capstyle="round")
                if np.isfinite(t):
                    dots(ax, [t], [y], SIDES[0], 60)
            ax.set_yticks([k - 1 - i for i in range(k)], labels=[r[0] for r in rows])
            ax.tick_params(axis="y", length=0, labelcolor=INK)
            ax.set_ylim(-0.6, k - 0.4)
            ax.spines["left"].set_visible(False)
            ax.grid(axis="x")
            ax.set_xlabel(xlabel)
            _numbers(ax.xaxis)
            _title(ax, title)
            return _save(fig, out_dir, stem)
        finally:
            plt.close(fig)


def instrument_plot(
    first_stage: dict, reduced_form: dict, *, xlabel: str, title: str, out_dir: str | Path,
    stem: str = "instrument",
) -> FigurePaths:
    """The instrument against the treatment and, on the same axis, against the outcome.

    Each panel is a dictionary: dots at ``x``, ``mean`` with 95% limits ``low`` and
    ``high``, ``label`` for dots with a name, a fitted ``line`` (its two x and y) and a
    ``ylabel``. The effect of the treatment is the slope on the right over the one on the
    left, so the instrument must show in both.
    """
    plt = _mpl()
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6))
        try:
            fig.subplots_adjust(left=0.085, right=0.985, bottom=0.16, top=0.8, wspace=0.22)
            fig.text(0.012, 0.975, title, fontsize=14, fontweight="bold", va="top", color=INK)
            for ax, d, color, head in zip(
                    axes, (first_stage, reduced_form), SIDES,
                    ("What it does to the treatment", "What it does to the outcome")):
                x, y, low, high = (np.asarray(d[k], dtype=float) for k in
                                   ("x", "mean", "low", "high"))
                ax.plot(*d["line"], color=color, linewidth=2, alpha=0.6, zorder=2)
                ax.vlines(x, low, high, color=color, linewidth=1.4, alpha=0.6, zorder=2)
                dots(ax, x, y, color, 40)
                if x.size <= 12:
                    for at, level, name in zip(x, y, d["label"]):
                        ax.annotate(str(name), (at, level), xytext=(6, 5), fontsize=8,
                                    textcoords="offset points", color=SOFT_INK)
                ax.set_title(head, loc="left", color=SOFT_INK)
                ax.set_xlabel(xlabel)
                ax.set_ylabel(d["ylabel"])
                ax.grid(axis="y")
                ax.margins(x=0.06)
                _numbers(ax.xaxis, x)
                _numbers(ax.yaxis)
            return _save(fig, out_dir, stem, bbox=None)
        finally:
            plt.close(fig)


def kink_fit_plot(
    running,
    outcome,
    cutoff: float,
    bandwidth: float,
    out_stem: str | Path,
    *,
    kernel: str = "triangular",
    donut: float = 0.0,
    estimate: KinkEstimate | None = None,
    cutoff_label: str | None = None,
    counterfactual: bool = True,
    names: tuple[str, str] | None = None,
) -> FigurePaths:
    """The data around ``cutoff`` with the weighted line on either side.

    The lines repeat the fit of the kink estimator (``natex.kink.estimate``), so
    kernel and design cannot drift apart; the slope change and its standard error
    come from ``estimate``. Rows outside the window are grey. With
    ``counterfactual`` the line from below is continued past the cutoff. A side with
    too few rows gets no line. ``names`` are the running variable and the outcome.
    """
    plt = _mpl()
    from natex.kink.estimate import _fit, _kernel_weights, _prepare, _validate_common

    _validate_common(cutoff, bandwidth, 1, kernel, donut, 0.05)
    running_arr = np.asarray(running, dtype=float).ravel()
    outcome_arr = np.asarray(outcome, dtype=float).ravel()
    prepared = _prepare(
        outcome_arr, running_arr, treatment=None, post=None, cutoff=cutoff, bandwidth=bandwidth,
        degree=1, kernel=kernel, donut=donut, covariates=None, clusters=None,
    )
    beta = None
    if all(count >= 2 for count in prepared.n_by_cell.values()):
        try:
            # [a_left, b_left, a_right, b_right] on powers of u = distance/bandwidth
            beta = _fit(prepared, prepared.y).beta
        except (np.linalg.LinAlgError, ValueError):
            beta = None  # degenerate design: the data without lines
    distance = running_arr - cutoff
    finite = np.isfinite(distance) & np.isfinite(outcome_arr)
    pad = 1.15 * bandwidth
    inside = finite & (np.abs(distance) <= bandwidth) & (np.abs(distance) >= donut)
    weight = np.zeros_like(distance)
    weight[inside] = _kernel_weights(distance[inside] / bandwidth, kernel)
    context = finite & (np.abs(distance) <= pad) & ~(inside & (weight > 0.0))
    fade = float(np.clip(14 / np.sqrt(max(prepared.y.size, 1)), 0.2, 0.9))
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6.8, 4.2))
        try:
            ax.scatter(running_arr[context], outcome_arr[context], s=12, color=MUTED, alpha=0.3,
                       linewidths=0, zorder=1)
            for m, color in ((prepared.x < 0, SIDES[0]), (prepared.x >= 0, SIDES[1])):
                ax.scatter(cutoff + prepared.x[m], prepared.y[m], s=16, color=color, alpha=fade,
                           linewidths=0, zorder=2)
            cut_line(ax, cutoff, cutoff_label or _full(float(cutoff)))
            if beta is not None:
                left, right = (np.linspace(*q, 64) for q in ((-bandwidth, 0.0), (0.0, bandwidth)))
                a_left, b_left, a_right, b_right = (float(b) for b in beta[:4])
                ax.plot(cutoff + left, a_left + b_left * left / bandwidth, color=SIDES[0],
                        linewidth=2.4, zorder=3, label="below the cutoff")
                ax.plot(cutoff + right, a_right + b_right * right / bandwidth, color=SIDES[1],
                        linewidth=2.4, zorder=3, label="above the cutoff")
                if counterfactual:
                    ax.plot(cutoff + right, a_left + b_left * right / bandwidth, color=SIDES[0],
                            linewidth=1.8, dashes=(3, 2), zorder=3, label="without a bend")
                ax.legend(loc="best")
            if estimate is not None:
                fig.text(0.02, -0.02, f"estimate {number_or_dash(estimate.tau)}, standard error "
                         f"{number_or_dash(estimate.se)}", fontsize=9, color=SOFT_INK, va="top")
            ax.set_xlim(cutoff - pad, cutoff + pad)
            ax.grid(axis="y")
            x_name, y_name = names if names is not None else ("running variable", "outcome")
            ax.set_xlabel(x_name)
            ax.set_ylabel(y_name)
            _numbers(ax.xaxis)
            _numbers(ax.yaxis)
            _title(ax, "Does the slope change at the cutoff?", 24)
            stem = Path(out_stem)
            return _save(fig, stem.parent, stem.name)
        finally:
            plt.close(fig)


# ---------------------------------------------------------------------------
# bundle glue (needs live objects; registers files in the bundle manifest)
# ---------------------------------------------------------------------------


def _num(x) -> float:
    """JSON-loaded number -> float; None/missing/non-numeric -> NaN, never 0.0."""
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return float(x)
    return float("nan")


def _best(bundle: ResultsBundle, block: str) -> dict:
    """The candidate or the summary of the configuration that the bundle reports."""
    return (best_config(bundle.results) or {}).get(block) or {}


def rdd_figures(
    bundle: ResultsBundle,
    dataset: Dataset,
    result: LoRD3Result,
    *,
    top_m: int = 5,
) -> dict[str, FigurePaths]:
    """All places that were tried, and what happens at the best one; registered in the bundle.

    ``outcome_jump`` and ``treatment_jump`` show the rows on both sides of the boundary, the
    fitted lines and a raincloud of either side. Needs the live dataset and scan: raw
    coordinates and memberships are not in results.json. ``dataset`` must hold what the bundle
    reports (:func:`natex.discover.best_dataset`), else ValueError.
    """
    from natex.sweep.figures import break_figure, column
    from natex.sweep.local import local_fit
    from natex.validate.placebo import across, signed_distance

    if not result.discoveries:
        raise ValueError("rdd_figures needs at least one discovery")
    out, best, spec = bundle.figures_dir, result.discoveries[0], dataset.spec
    cand, summary = _best(bundle, "candidate"), _best(bundle, "summary")
    if (cand.get("design", "rdd") != "rdd"
            or cand.get("treatment") not in (None, spec.treatment)
            or sorted(cand.get("forcing") or spec.forcing) != sorted(spec.forcing)):
        raise ValueError(
            f"this bundle reports {_candidate_label(cand)}, but the dataset is {spec.treatment} ~ "
            f"{', '.join(spec.forcing)}: pass natex.discover.best_dataset(dataset, report) and a "
            "scan of it")
    top = result.top(top_m)
    figs: dict[str, FigurePaths] = {}
    figs["discovery_scatter"] = discovery_scatter(
        dataset.Z[[d.center_index for d in result.discoveries]],
        np.array([d.llr for d in result.discoveries], dtype=float),
        top_centers=dataset.Z[[d.center_index for d in top]],
        top_normals=np.array([d.normal for d in top], dtype=float),
        names=list(spec.forcing),
        out_dir=out,
    )
    place = summary.get("cutoff") if len(spec.forcing) == 1 else None
    if len(spec.forcing) == 1:
        name, x = spec.forcing[0], dataset.Z[:, 0]
        upper = best.group1 if best.normal[0] > 0 else ~best.group1
        cutoff = float(x[best.members[upper]].min()) if place is None else place
        where = summary.get("where") or f"{name} = {_full(cutoff)}"
    else:
        name, where = "distance to the boundary (standard deviations)", "the boundary"
        x, first = across(dataset, best)
        x, cutoff = x - first, 0.0
    figs["density_hist"] = density_hist(
        signed_distance(dataset, best) if place is None else x - place,
        out_dir=out,
        p_value=summary.get("density_p"),
    )
    for role, target in (("outcome_jump", spec.outcome), ("treatment_jump", spec.treatment)):
        if target is None:
            continue
        y = dataset.df[target].to_numpy(dtype=float, na_value=np.nan)
        fit = local_fit(x, y, cutoff, "jump")
        if fit.lines is None:
            continue
        figs[role] = break_figure(
            column(name, x, "distance" if len(spec.forcing) > 1 else "linear"),
            column(target, y), out, role, cutoff=cutoff, width=fit.bandwidth, lines=fit.lines,
            title=f"How {target} changes at {where}", method="Regression discontinuity",
            cut=where.split(" = ")[-1].replace("the ", ""))
    for key, paths in figs.items():
        bundle.add_figure(key, paths.png, paths.pdf)
    bundle.save()
    return figs


def did_figures(
    bundle: ResultsBundle,
    panel: CategoricalPanel,
    discovery: DiDDiscovery,
    *,
    control: str = "dd",
) -> dict[str, FigurePaths]:
    """Standard did figures (pretrend + forest); same manifest contract.

    Forest rows come from the bundle's best config (ci = tau ± 1.96 se; NaN
    se -> point without whiskers). ``discovery`` must be the reported one, else ValueError.
    """
    from natex.did.effects import period_gaps

    cand, summary = _best(bundle, "candidate"), _best(bundle, "summary")
    drawn = jsonable({"t0": discovery.t0, "subset_values": discovery.subset_values})
    if cand.get("design", "did") != "did" or any(
            summary.get(k) not in (None, v) for k, v in drawn.items()):
        raise ValueError(
            f"this bundle reports {_candidate_label(cand)}, T0 = {_full(summary.get('t0'))}, "
            f"{_subset(summary)}, but the discovery is T0 = {_full(drawn['t0'])}, {_subset(drawn)}")
    out = bundle.figures_dir
    g = period_gaps(panel, discovery, control)
    figs: dict[str, FigurePaths] = {
        "pretrend": pretrend_plot(g.times, g.gap, g.t0, n=g.n, out_dir=out)
    }
    effects = summary.get("effects") or {}
    labels: list[str] = []
    tau: list[float] = []
    lo: list[float] = []
    hi: list[float] = []
    for name in ("dd", "synthetic", "gess"):
        block = effects.get(name)
        if not isinstance(block, dict):
            continue
        t, s = _num(block.get("tau")), _num(block.get("se"))
        labels.append(name)
        tau.append(t)
        lo.append(t - 1.96 * s)
        hi.append(t + 1.96 * s)
    if labels:
        figs["effect_forest"] = effect_forest(labels, tau, lo, hi, out_dir=out)
    for name, paths in figs.items():
        bundle.add_figure(name, paths.png, paths.pdf)
    bundle.save()
    return figs
