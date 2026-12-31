"""Columns that were fixed before the treatment, held constant in the search and the estimates.

The papers let every other column into the background of the search and into both stages of the
estimate. A column that is a result of the treatment would take a part of the effect with it, so
natex only holds those constant that somebody declared as older than the treatment.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from natex.validate.placebo import MOST_LEVELS

ROWS_EACH = 10  # rows, or units, for every number that is held constant; with fewer, none is


def as_numbers(columns: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Columns to hold constant, as numbers, and the column that each number came from.

    A text becomes one yes/no number for each of its common values but the first, and a gap counts
    as the average, with a yes/no number of its own. Names that hardly repeat tell nothing.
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
    return np.stack(numbers, axis=1) if numbers else np.empty((len(columns), 0)), source


def in_deviations(
    W: np.ndarray, rows: np.ndarray, unit: np.ndarray | None = None
) -> np.ndarray | None:
    """``W`` in standard deviations around its mean among ``rows``, or None when these are too
    few for so many numbers: they would follow single rows, or single units."""
    W = W[:, np.ptp(W[rows], axis=0) > 0] if rows.any() else W[:, :0]
    n = rows.sum() if unit is None else np.unique(unit[rows]).size
    if W.shape[1] == 0 or n < ROWS_EACH * W.shape[1]:
        return None
    return (W - W[rows].mean(axis=0)) / W[rows].std(axis=0)


def explained(
    Y: np.ndarray, W: np.ndarray, X: np.ndarray, rows: np.ndarray,
    unit: np.ndarray | None = None, weight: np.ndarray | float = 1.0,
) -> np.ndarray | None:
    """What ``W`` says about ``Y`` beside ``X``, which has one row for each of ``rows``. The slopes
    come from ``rows``, the answer is for the whole table; None when ``rows`` are too few."""
    W = in_deviations(W, rows, unit)
    if W is None:
        return None
    root = np.sqrt(weight * np.ones(rows.sum()))
    both = np.c_[X, W[rows]] * root[:, None]
    slopes = np.linalg.lstsq(both, (Y[rows].T * root).T, rcond=1e-9)[0]
    return W @ slopes[X.shape[1]:]
