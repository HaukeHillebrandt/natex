"""From the cutoffs that a search has found to places at which DEE can measure.

The paper pools the places of every discontinuity of a treatment, whatever its running variable:
a cutoff in the score shows the effect at one score only, and a cutoff in the age, which crosses
all scores, shows it at the others. Here the search finds whole cutoffs (``natex.rdd``).
:func:`pool` decides which of them can be used together, which rows count and in what columns
rows should be alike, and :meth:`Pool.places` divides the rows along every cutoff into places.
``natex survey`` and ``natex debias`` share them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from natex.data.levels import in_other_words
from natex.data.spec import Dataset, DatasetSpec
from natex.dee.vknn import (
    Cutoff,
    QuasiExperiment,
    VKNNResult,
    nearest_cutoff,
    places_along,
    strong_experiments,
)
from natex.rdd.evidence import Design
from natex.rdd.roles import groupings, steady, units
from natex.sweep.columns import ColumnTable
from natex.sweep.local import pick_bandwidth
from natex.words import format_number

USABLE = ("credible", "design")  # what the search calls a cutoff without an objection
MOST_ROWS = 20_000  # the places use the 3,200 rows nearest to a cutoff
MOST_GAPS = 0.1  # share of the rows that a further cutoff may cost
FEWEST_GROUPS = 3  # places along a cutoff
STRAIGHT = 0.7  # part of the widest window without a visible bend that the places use


@dataclass(frozen=True, eq=False)
class _Axis:
    """What crosses a cutoff, or tells its places apart: a column, or the distance from a line
    in several columns."""

    name: str
    values: np.ndarray  # of every row of the table
    show: Callable[[float], str] = format_number


@dataclass(frozen=True)
class Pool:
    """The cutoffs of one treatment that are used together, and the rows that measure at them."""

    data: Dataset  # one row per person; its forcing columns are those of the two surfaces
    designs: list[Design]  # the best first
    cutoffs: list[Cutoff]  # the same ones, in the rows of ``data``
    owner: np.ndarray  # the cutoff at which every row measures, -1 for none
    along: list[_Axis | None]  # what tells the places of every cutoff apart
    alike: list[str]  # columns in which treated and untreated rows are compared
    moved: list[str]  # columns that jump at a cutoff as well, so not among these
    not_used: dict[str, str]  # further cutoffs, and why they are left out
    lost: float  # share of the rows with a gap in one of the forcing columns after the first

    @property
    def running(self) -> list[str]:
        return list(dict.fromkeys(name for d in self.designs for name in d.running))

    @property
    def n_axes(self) -> int:
        """How many forcing columns of ``data``, the first ones, cross a cutoff. A column that
        only tells the places of a single axis apart comes after them."""
        return len({tuple(c.normal) for c in self.cutoffs})

    @property
    def where(self) -> str:
        """The cutoffs in words, to follow "along"."""
        if len(self.designs) == 1:
            return self.designs[0].where
        if self.n_axes == 1:
            return f"the {len(self.designs)} cutoffs of {self.designs[0].running[0]}"
        return f"the cutoffs {listed([d.where for d in self.designs])}"

    def places(self, outcome: str) -> VKNNResult:
        """The places along every cutoff at which the treatment clearly jumps, among the rows
        with an outcome. ``QuasiExperiment.cutoff`` tells along which one it lies. Named after
        the treatment, no outcome is read; else the rows of a place reach only as far as the
        outcome follows straight lines."""
        data, found = self.data.with_outcome(outcome), []
        for i, c in enumerate(self.cutoffs):
            mine = (self.owner == i) & np.isfinite(data.y)
            if outcome != data.spec.treatment:
                mine &= np.abs(c.position - c.at) < STRAIGHT * pick_bandwidth(
                    c.position[self.owner == i], data.y[self.owner == i], c.at, "jump")
            found += [replace(p, cutoff=i) for p in places_along(data, c, np.flatnonzero(mine))]
        return strong_experiments(data, VKNNResult(
            found, np.arange(len(found)), np.empty(0, int), k_prime=0, t_side=0))

    def label(self, place: QuasiExperiment) -> str:
        """What sets a place apart from the others: its cutoff, if there are several, and the
        middle of its rows along the column that divides them."""
        beside = self.along[place.cutoff]
        at = self.designs[place.cutoff].where
        if beside is None:
            return at
        middle = f"{beside.name} near {beside.show(beside.values[place.members].mean())}"
        return f"{at}, {middle}" if len(self.designs) > 1 else middle


def listed(names: list[str], most: int = 3) -> str:
    """A, B and C, or A, B, C and 4 more."""
    if len(names) > most + 1:
        names = [*names[:most], f"{len(names) - most} more"]
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def pool(
    frame: pd.DataFrame, designs: list[Design], *, others: Iterable[str], outcomes: list[str],
    ignored: Iterable[str] = (), unit: str | None = None, rng: np.random.Generator,
) -> Pool:
    """Every usable cutoff of the best design's treatment, the best first, with its rows.

    ``others`` are running variables that the treatment leaves alone. With a single axis the
    places are told apart by the one of them that says most about who is treated; cutoffs in
    different columns are told apart by each other's columns. ``ignored`` columns and the
    ``outcomes`` are never compared.
    """
    treatment = designs[0].treatment
    t = numbers(frame, treatment)
    usable = [d for d in designs if d.treatment == treatment and d.status in USABLE]
    cuts, not_used = _together(usable or designs[:1], t)
    axes = {_key(d): _axis(d) for d in cuts}
    first = axes[_key(cuts[0])]

    # every column was tested at the cutoffs: what jumps there may be an effect of the treatment
    moved = {name for d in cuts for name in changes(d)}
    controls = [c for c in dict.fromkeys((*(v for d in cuts for v in d.running), *others,
                                          *frame.columns))
                if c not in {treatment, unit, *outcomes, *moved, *ignored}
                and in_other_words(frame[c], frame[treatment], treatment) is None]

    # --- what tells the places along every cutoff apart --------------------------------
    whole = np.isfinite(t) & np.isfinite(first.values)
    known = np.all([whole, *(np.isfinite(a.values) for a in axes.values())], axis=0)
    beside = axes
    if len(axes) == 1:
        beside = {c: _Axis(c, numbers(frame, c)) for c in others if c in controls
                  and (c not in cuts[0].running or len(cuts[0].running) > 1)}
    along = {own: beside.get(_second({key: a.values[known] for key, a in beside.items()
                                      if a is not axis}, t[known], axis.values[known]))
             for own, axis in axes.items()}
    space = list(dict.fromkeys((*axes.values(), *(a for a in along.values() if a is not None))))
    known &= np.all([np.isfinite(a.values) for a in space], axis=0)
    rows = np.flatnonzero(known)
    for axis in axes.values():  # the same people may repeat along one axis and not along another
        rows = rows[one_row_each(frame.iloc[rows].drop(columns=outcomes), unit, t[rows],
                                 axis.values[rows], rng)]
    if rows.size > MOST_ROWS:
        rows = np.sort(rng.choice(rows, MOST_ROWS, replace=False))

    columns = {a.name if a.name in controls and i >= len(axes) else f"position across {a.name}":
               a.values for i, a in enumerate(space)}
    data = Dataset(frame.assign(**columns).iloc[rows], DatasetSpec(
        treatment=treatment, forcing=list(columns), covariates=controls))
    cutoffs, beside = [], []
    for d in cuts:
        (position, at), axis, other = _across(d), axes[_key(d)], along[_key(d)]
        beside.append(None if other is None else replace(other, values=other.values[rows]))
        cutoffs.append(Cutoff(position[rows], at, np.eye(len(space))[space.index(axis)],
                              None if other is None else other.values[rows]))
    unusable = data.excluded  # names, ids, free text
    return Pool(data, cuts, cutoffs, nearest_cutoff(data, cutoffs), beside,
                [c for c in controls if c not in unusable], sorted(moved), not_used,
                float(1 - known.sum() / max(whole.sum(), 1)))


def numbers(frame: pd.DataFrame, name: str) -> np.ndarray:
    return pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def changes(d: Design) -> set[str]:
    """The columns that jump at a cutoff besides the treatment."""
    return {c["column"] for c in d.also_changes} | {o.outcome for o in d.outcomes if o.moved}


def _across(d: Design) -> tuple[np.ndarray, float]:
    """Every row's position on the axis that crosses the cutoff, and where the cutoff is. A line
    in several columns was found around one point of it; here it is followed through all rows,
    since the treatment has to jump anew at every place."""
    b = d.boundary
    if len(b.running) == 1:
        return b.position, b.cutoff
    z = np.stack([v.values for v in b.running], axis=1)
    return (z - b.center) / b.scale @ b.normal, 0.0


def _key(d: Design) -> str:
    """The cutoffs of one column share its axis; a line in several has one of its own."""
    return d.running[0] if len(d.running) == 1 else d.where


def _axis(d: Design) -> _Axis:
    b = d.boundary
    if len(b.running) == 1:
        return _Axis(d.running[0], b.running[0].values, b.running[0].show)
    return _Axis(f"the distance from {d.where}", _across(d)[0])


def _together(designs: list[Design], t: np.ndarray) -> tuple[list[Design], dict[str, str]]:
    """The designs whose places can be pooled, and why others cannot."""
    used, not_used = designs[:1], {}
    known = np.isfinite(t) & np.isfinite(_axis(designs[0]).values)
    for d in designs[1:]:
        why = None
        for o in used:
            if results := sorted(set(d.running) & changes(o)):
                why = (f"{listed(results)} itself changes at {o.where}, so it may be an effect of "
                       f"{d.treatment}")
            elif rivals := sorted(set(o.running) & changes(d)):
                why = f"not only {d.treatment} changes there, but also {listed(rivals)}"
        both = known & np.isfinite(_axis(d).values)
        lost = float(1 - both.sum() / max(known.sum(), 1))
        if why is None and lost > MOST_GAPS:
            why = f"{lost:.0%} of the rows do not report {listed(d.running)}"
        if why is None:
            used, known = [*used, d], both
        else:
            not_used[d.where] = why
    return used, not_used


def _level(t: np.ndarray, x: np.ndarray) -> np.ndarray:
    """The mean of ``t`` among the rows with a similar ``x``, in twenty groups."""
    out = np.empty(t.size)
    for part in np.array_split(np.argsort(x, kind="stable"), 20):
        out[part] = t[part].mean()
    return out


def _second(columns: dict[str, np.ndarray], t: np.ndarray, x: np.ndarray) -> str | None:
    """The column along which the places lie: beyond the position ``x`` across the cutoff, it
    tells most about who is treated, so the plain comparison may go wrong differently there.
    Rows with a gap in it are lost, so a column that nearly every row reports comes first."""
    rest, told = t - _level(t, x), {}
    for name, v in columns.items():
        known = np.isfinite(v)
        if known.mean() >= 0.5 and np.unique(v[known]).size > FEWEST_GROUPS:
            told[name] = known.mean() >= 0.9, float(np.var(_level(rest[known], v[known])))
    return max(told, key=told.get) if told else None


def _evenly_spaced(values: np.ndarray) -> bool:
    """Do most values lie one step apart, like points, months of birth or round sums? Those
    repeat among strangers."""
    gaps = np.diff(values)
    if gaps.size == 0:
        return True
    alike = np.unique(np.round(gaps / np.median(gaps), 1), return_counts=True)[1]
    return alike.max() >= gaps.size / 2


def one_row_each(frame: pd.DataFrame, unit: str | None, t: np.ndarray, x: np.ndarray,
                 rng: np.random.Generator) -> np.ndarray:
    """Five visits of one patient are one patient: keep one row of each, drawn at random.

    Rows belong together when the declared unit says so; when a finely measured position
    repeats to the last digit; when an id column keeps its rows at one position that other ids
    share (a column with fewer values, like an age band, only labels positions); or when
    treatment is given to whole groups of rows. ``frame`` holds no outcome.
    """
    groups = groupings(ColumnTable(len(frame), [], {}, []), frame, t, unit)
    values, spot, count = np.unique(x, return_inverse=True, return_counts=True)
    if unit in frame.columns:
        ids = groups[0][1]
    elif np.median(count) >= 2 and not _evenly_spaced(values[count > 1]):
        ids = spot
    else:
        ids = next((g for _, g in groups if steady(x, g) is not None
                    and np.unique(g).size > 1.1 * values.size), None)
        ids = units(groups, t, [x]) if ids is None else ids
    if ids is None:
        return np.arange(t.size)
    order = rng.permutation(np.flatnonzero(ids >= 0))
    return np.sort(order[np.unique(ids[order], return_index=True)[1]])
