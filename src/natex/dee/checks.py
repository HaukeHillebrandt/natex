"""Could the jump at a place have another cause than the treatment? Two tests, at every place.

Rows must not have chosen their side (their number jumps then), and nothing else that is on
record may jump there, as the paper asks of every neighbourhood before it measures. A place that
fails is left out. When most places along a cutoff fail, or all its rows together show a jump,
the others are no better: they are those at which the same fault was missed. A scan knows no
whole cutoff; there the places that passed are taken together, and the rows of the whole table
are counted along the column in which the treatment of a place changes.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace

import numpy as np
from scipy import stats

from natex.data.spec import Dataset
from natex.dee.cutoffs import listed
from natex.dee.vknn import QuasiExperiment, VKNNResult
from natex.validate.density import RowJump, row_jump
from natex.validate.placebo import (
    _holm,
    across,
    common_jump,
    covariate_jump,
    straight_width,
)

ALPHA = 0.05


@dataclass(frozen=True)
class CheckedPlaces:
    """The places that passed, and what was found at the others."""

    kept: VKNNResult
    dropped: list[dict]  # {"place", "reason"}
    n: int  # places tested
    chosen: int  # places where the number of rows jumps
    moved: dict[str, int]  # column -> places where it jumps
    whole: list[str]  # columns that jump when all rows along a cutoff are taken together, or
    # all places of a scan
    rest: dict[str, int]  # why places without a fault of their own were left out -> their number
    few: int  # places with too few rows to notice if their number had doubled
    bare: int  # places at which no column was left to test
    yes_no: list[str]  # the columns with two values: one may state the rule, with a few errors

    def sentences(self, treatment: str, hint: str = "") -> list[str]:
        """What a reader has to know about the tests. ``hint`` says how to leave out a column."""
        often, places = Counter(self.moved).most_common(), f"{self.n} place{'s' * (self.n != 1)}"
        out, many = [], list(dict.fromkeys([
            *self.whole, *(name for name, k in often if self._beyond_chance(k))]))
        faults = [f"at {self.chosen} the number of rows jumps, too, so they may have chosen their "
                  "side"] * (self.chosen > 0)
        faults += [f"at {k} {name} jumps, too" for name, k in often[:3]]
        faults += [f"at some {len(often) - 3} more columns jump"] * (len(often) > 3)
        faults += [f"{k} because {why}, so the same fault may only have been missed there"
                   for why, k in self.rest.items()]
        if faults:
            chance = "" if self._beyond_chance(len(self.dropped), 2 * ALPHA) else (
                " By chance alone, this happens at one or two places in twenty.")
            were = "was" if len(self.dropped) == 1 else "were"
            out.append(f"{len(self.dropped)} of {places} {were} left out: {'; '.join(faults)}."
                       f"{chance}")
        if many:
            one = len(many) == 1
            rule = f"only state{'s' * one} the rule or " if set(many) & set(self.yes_no) else ""
            out.append(f"If {listed(many)} {rule}{'is a result' if one else 'are results'} of "
                       f"{treatment}, leave {'it' if one else 'them'} out{hint}; if not, "
                       f"{'it' if one else 'they'} may be what moves the outcome.")
        if self.few:
            out.append(f"At {self.few} of {places} there are too few rows to notice if their "
                       "number had doubled at the cutoff.")
        if self.bare:
            where = "" if self.bare == self.n else f" at {self.bare} of {places}"
            out.append(f"No other column could be tested{where}, so nothing shows that the two "
                       "sides are alike in anything else.")
        return out

    def _beyond_chance(self, k: int, level: float = ALPHA) -> bool:
        """Do more places fail than tests at this level explain?"""
        return stats.binom.sf(k - 1, self.n, level) < ALPHA


def _straight(
    dataset: Dataset, places: list[QuasiExperiment], columns: list[str],
) -> dict[str, float]:
    """How far from a known cutoff every column follows straight lines, from the rows of all
    places along it: a single place has too few to tell a bend from noise, but a bend that is not
    seen looks like a jump."""
    x = np.full(dataset.n, np.nan)
    for e in places:
        s, cutoff = across(dataset, e)
        x[e.members] = s[e.members] - cutoff
    return {name: straight_width(x, dataset.df[name], 0.0) for name in columns}


def _rows_of_a_scan(
    dataset: Dataset, e: QuasiExperiment, s: np.ndarray, cutoff: float, rng: np.random.Generator,
) -> RowJump:
    """Does the number of rows jump at a place of a scan? Its own rows are too few to tell. So
    every row of the table is counted along one column, unless the treatment of the rows of the
    place changes clearly less along it than across the border that the scan drew."""
    column = dataset.recorded.Z[:, int(np.argmax(np.abs(e.normal)))]  # before ties were spread
    at, change = _switch(column[e.members], dataset.T[e.members])
    if change > 0.9 * _switch(e.group1, dataset.T[e.members])[1]:
        s, cutoff = column, at
    return row_jump(s, cutoff, rng)


def _switch(x: np.ndarray, t: np.ndarray) -> tuple[float, float]:
    """The value of ``x`` from which on ``t`` differs most from before, and by how much."""
    order = np.argsort(x, kind="stable")
    x, t = x[order], t[order]
    below = np.flatnonzero(x[1:] > x[:-1]) + 1
    if not below.size:
        return np.nan, np.nan
    change = (np.cumsum(t)[below - 1] - below * t.mean()) ** 2 / (below * (t.size - below))
    return float(x[below[np.argmax(change)]]), float(change.max())


def _missed(dataset: Dataset, passed: list[tuple[tuple, dict]], columns: list[str]) -> list[str]:
    """The columns that jump at the places of a scan that passed, taken together."""
    p = {name: common_jump([at for at, test in passed if np.isfinite(test[name])],
                           dataset.df[name], dataset.T)
         for name in columns if name not in dataset.spec.forcing}  # a place's shape bends these
    return [name for name, q in _holm(p).items() if q <= ALPHA]


def check_places(
    dataset: Dataset, found: VKNNResult, rng: np.random.Generator,
    columns: Iterable[str] | None = None,
    label: Callable[[QuasiExperiment], str] = lambda e: f"place at row {e.center_index}",
    whole: Sequence[tuple[str, list[str]]] = (),
) -> CheckedPlaces:
    """Both tests at every place, for ``columns`` or all covariates of the dataset. A column that
    is searched for cutoffs is tested as well, wherever it does not itself say on which side a
    row lies. ``whole`` holds, for every known cutoff, its name and the columns that jump when
    all rows along it are taken together; without it these are the places of a scan. Never reads
    the outcome."""
    columns = dataset.spec.covariates if columns is None else list(columns)
    scan = not whole
    faults, tests, moved, chosen, few, bare = [], [], Counter(), 0, 0, 0
    straight = [_straight(dataset, [e for e in found.experiments if e.cutoff == i], columns)
                for i in range(len(whole))]
    for place in found.experiments:
        s, cutoff = across(dataset, place)
        rows = _rows_of_a_scan(dataset, place, s, cutoff, rng) if scan else row_jump(s, cutoff, rng)
        reach = 1.001 * float(np.nanmax(np.abs(s[place.members] - cutoff)))
        width = {} if scan else straight[place.cutoff]
        tests.append(((s, cutoff, reach), {
            name: covariate_jump(s, dataset.df[name], cutoff, window=float(np.fmin(
                reach, width.get(name, reach))))[0] for name in columns}))
        p = _holm(tests[-1][1])
        jumps = [name for name, q in p.items() if q <= ALPHA]
        few += rows.passed is None
        bare += not np.isfinite(list(p.values())).any()
        chosen += rows.passed is False
        moved.update(jumps)
        faults.append("rows may have chosen their side" if rows.passed is False else
                      f"{', '.join(jumps)} jumps there, too" if jumps else None)
    if scan:  # its places belong to no cutoff and are one group
        whole = [("", _missed(
            dataset, [t for t, f in zip(tests, faults, strict=True) if f is None], columns))]
    along, spoilt = [e.cutoff for e in found.experiments], {}
    for i in set(along):
        here = [f for f, j in zip(faults, along, strict=True) if j == i]
        where, names = whole[i]
        if names:
            spoilt[i] = f"{listed(names)} jump{'s' * (len(names) == 1)} " + (
                "when the places that passed are taken together" if scan else
                f"along the whole cutoff {where}")
        elif len(here) - here.count(None) > len(here) / 2:
            spoilt[i] = f"most others{' along the same cutoff' * (len(set(along)) > 1)} failed"
    reasons = [f or spoilt.get(i) for f, i in zip(faults, along, strict=True)]
    keep = np.flatnonzero([why is None for why in reasons])
    return CheckedPlaces(
        replace(found, experiments=[found.experiments[k] for k in keep],
                accepted=found.accepted[keep]),
        [{"place": label(e), "reason": why}
         for e, why in zip(found.experiments, reasons, strict=True) if why],
        len(faults), chosen, dict(moved), sorted({name for _, names in whole for name in names}),
        dict(Counter(why for f, why in zip(faults, reasons, strict=True) if why and not f)),
        few, bare, [name for name in columns if dataset.df[name].nunique() == 2])
