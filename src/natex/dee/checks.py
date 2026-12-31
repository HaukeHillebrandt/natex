"""Could the jump at a place have another cause than the treatment? Two tests, at every place.

Rows must not have chosen their side (their number jumps then), and nothing else that is on
record may jump there, as the paper asks of every neighbourhood before it measures. A place that
fails is left out. When most places along a cutoff fail, the others are no better: they are
those at which the same fault was missed.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace

import numpy as np

from natex.data.spec import Dataset
from natex.dee.vknn import QuasiExperiment, VKNNResult
from natex.validate.density import row_jump
from natex.validate.placebo import _holm, across, covariate_jump

ALPHA = 0.05


@dataclass(frozen=True)
class CheckedPlaces:
    """The places that passed, and what was found at the others."""

    kept: VKNNResult
    dropped: list[dict]  # {"place", "reason"}
    n: int  # places tested
    chosen: int  # places where the number of rows jumps
    moved: dict[str, int]  # column -> places where it jumps
    rest: int  # places without a fault, left out because most others along their cutoff failed
    few: int  # places with too few rows to notice if their number had doubled
    bare: int  # places at which no column was left to test

    def sentences(self, treatment: str) -> list[str]:
        """What a reader has to know about the tests."""
        out = []
        if self.chosen:
            out.append(f"At {self.chosen} of {self.n} places the number of rows jumps, too: rows "
                       "may have chosen their side there.")
        for name, k in self.moved.items():
            out.append(f"At {k} of {self.n} places {name} jumps, too. If it is a result of "
                       f"{treatment}, leave it out of the table; if not, it may be what moves "
                       "the outcome.")
        if self.rest:
            out.append("Where most places along a cutoff fail, the others were left out as well: "
                       "the same fault may only have been missed there.")
        if self.few:
            out.append(f"At {self.few} of {self.n} places there are too few rows to notice if "
                       "their number had doubled at the cutoff.")
        if self.bare:
            out.append(f"At {self.bare} of {self.n} places no other column could be tested, so "
                       "nothing shows that the two sides are alike in anything else.")
        return out


def check_places(
    dataset: Dataset, found: VKNNResult, rng: np.random.Generator,
    columns: Iterable[str] | None = None,
    label: Callable[[QuasiExperiment], str] = lambda e: f"place at row {e.center_index}",
) -> CheckedPlaces:
    """Both tests at every place, for ``columns`` or all covariates of the dataset. A column that
    is searched for cutoffs is tested as well, wherever it does not itself say on which side a
    row lies. Never reads the outcome."""
    columns = dataset.spec.covariates if columns is None else list(columns)
    faults, moved, chosen, few, bare = [], Counter(), 0, 0, 0
    for place in found.experiments:
        s, cutoff = across(dataset, place)
        rows = row_jump(s, cutoff, rng)
        reach = 1.001 * float(np.nanmax(np.abs(s[place.members] - cutoff)))
        p = _holm({name: covariate_jump(s, dataset.df[name], cutoff, window=reach)[0]
                   for name in columns})
        jumps = [name for name, q in p.items() if q <= ALPHA]
        few += rows.passed is None
        bare += not np.isfinite(list(p.values())).any()
        chosen += rows.passed is False
        moved.update(jumps)
        faults.append("rows may have chosen their side" if rows.passed is False else
                      f"{', '.join(jumps)} jumps there, too" if jumps else None)
    along = np.array([e.cutoff for e in found.experiments])
    failed = np.array([f is not None for f in faults], dtype=bool)
    lost = np.array([failed[along == i].mean() > 0.5 for i in along], dtype=bool)
    keep = np.flatnonzero(~failed & ~lost)
    return CheckedPlaces(
        replace(found, experiments=[found.experiments[i] for i in keep],
                accepted=found.accepted[keep]),
        [{"place": label(e), "reason": f or "most places along this cutoff failed"}
         for e, f, gone in zip(found.experiments, faults, lost, strict=True) if f or gone],
        len(faults), chosen, dict(moved), int((lost & ~failed).sum()), few, bare)
