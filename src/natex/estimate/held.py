"""Columns that were fixed before the treatment, held constant in the search and the estimates.

The LoRD3 paper lets every other column into the background of the search and into both stages of
the estimate. A column that is a result of the treatment would take a part of the effect with it,
so natex only holds those constant that somebody declared as older than the treatment. Only
``lord3_scan``, the copy of the paper's scan, has the other columns in its background, too.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from natex.validate.placebo import MOST_LEVELS

ROWS_EACH = 10  # rows, or units, for every number that is held constant; with fewer, none is
OWN = 0.1  # how much neighbours must differ in a column, as a share of what any two rows do


@dataclass(frozen=True)
class Held:
    """Columns to hold constant, as numbers."""

    values: np.ndarray
    source: tuple[str, ...]  # the column that each number came from

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(self.source))

    def among(self, rows: np.ndarray, z: np.ndarray, unit: np.ndarray | None = None) -> Held | None:
        """What can be held constant among ``rows``, in standard deviations around its mean there.

        A column that is only another name for the running variables ``z`` is left out: an age
        group changes exactly where a rule for an age starts, and would take its jump away.
        Neighbours in ``z`` then agree in it. None when nothing is left, or when the rows (or
        units) are too few for so many numbers: they would follow single ones.
        """
        W, one = self.values, np.flatnonzero(rows)
        if unit is not None:
            one = one[np.unique(unit[one], return_index=True)[1]]
        if one.size < 3:
            return None
        use = np.ptp(W[one], axis=0) > 0
        for along in [z, *(z.T[:, :, None] if z.shape[1] > 1 else ())]:  # together, and each alone
            near = NearestNeighbors().fit(along[one]).kneighbors(
                along[one], 2, return_distance=False)
            near = one[np.where(near[:, 0] == np.arange(one.size), near[:, 1], near[:, 0])]
            use &= ((W[one] - W[near]) ** 2).mean(axis=0) > OWN * 2.0 * W[one].var(axis=0)
        if not use.any() or one.size < ROWS_EACH * use.sum():
            return None
        W = W[:, use]
        return Held((W - W[rows].mean(axis=0)) / W[rows].std(axis=0),
                    tuple(name for name, u in zip(self.source, use, strict=True) if u))

    def say(
        self, Y: np.ndarray, X: np.ndarray, rows: np.ndarray, weight: np.ndarray | float = 1.0,
        unit: np.ndarray | None = None,
    ) -> np.ndarray:
        """What these columns say about ``Y`` beside ``X``, which has one row for each of
        ``rows``. The slopes come from ``rows``, the answer is for the whole table.

        Each of ``rows`` (or units) is told by the others alone. Slopes follow the deviations of
        the rows that they are fitted to and have an error of their own: with them, what is left
        would scatter too little, and the error of a jump would look smaller than it is.
        """
        root, k = np.sqrt(weight * np.ones(rows.sum())), X.shape[1]
        both = np.c_[X, self.values[rows]]
        slopes = np.linalg.lstsq((both.T * root).T, (Y[rows].T * root).T, rcond=1e-9)[0]
        said, rest = self.values @ slopes[k:], Y[rows] - both @ slopes
        q, r = np.linalg.qr((both.T * root).T)
        new = np.abs(np.diag(r))[k:] > 1e-9 * np.abs(np.diag(r)).max()  # beside those before
        own = (q[:, k:][:, new] ** 2).sum(axis=1)  # weight of a row in what is said about it
        if unit is not None:
            ids = np.unique(unit[rows], return_inverse=True)[1]
            own = np.bincount(ids, own)[ids]
        own = np.minimum(own, 0.5)
        said[rows] -= (rest.T * own / (1.0 - own)).T
        return said


def as_numbers(columns: pd.DataFrame) -> Held:
    """A text becomes one yes/no number for each of its common values but the first, and a gap
    counts as the average, with a yes/no number of its own. Names that hardly repeat tell nothing.
    """
    numbers: list[np.ndarray] = []
    source: list[str] = []
    for name, s in columns.items():
        if pd.api.types.is_numeric_dtype(s):
            v = s.to_numpy(dtype=float, na_value=np.nan)
            gap = ~np.isfinite(v)
            new = [] if gap.all() else [np.where(gap, v[~gap].mean(), v)]
        else:
            gap = s.isna().to_numpy()
            top = s.value_counts().index[1:MOST_LEVELS]
            new = [] if s.nunique() > 0.5 * (~gap).sum() else [
                (s == level).to_numpy(dtype=float, na_value=0.0) for level in top]
        new += [gap.astype(float)] if new and gap.any() else []
        numbers += new
        source += [str(name)] * len(new)
    return Held(np.stack(numbers, axis=1) if numbers else np.empty((len(columns), 0)),
                tuple(source))
