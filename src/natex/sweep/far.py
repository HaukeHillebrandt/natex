"""Single values that lie far from everything around them: a typing error, or one odd year.

One income that is ten times too large lifts the average of four places for a year, and it hides
what these places do for good. So such a value is nobody's event but that of its own unit: no
comparison of several units counts it, and none of rows (:func:`natex.sweep.designs.part_of`). A
note names every one of them, for it may be a mistake in the table.

In a panel a value is compared with the ``NEXT`` values before it and after it of the same unit,
without what all units share. It is odd if it is ``ODD`` times as far from both as a unit usually
moves from one period to the next, and ``FAR`` times as far as these values lie from each other:
a series that begins to grow is no mistake. Where several units are off in the same period that is
an event, and nothing is left out. In any table a value is far out if it lies ``FAR`` times the
range of all others beyond them. And where more than one value in a hundred is like that, that is
how these numbers are.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from natex.sweep.subset import _median

FAR = 3.0  # ranges of all other values
ODD = 20.0  # usual changes of a unit from one period to the next
NEXT = 3
RARE = 0.01  # of all values: more of them are no odd ones
FEWEST = 20  # values that tell what is usual
TOGETHER = 5  # units from which on their median says what they share in a period
GAUSS = 0.954  # median change from one value to the next, if these are normal with variance one


def beyond_all(y: np.ndarray) -> np.ndarray:
    """Which values lie far beyond all others, on either side?"""
    known = np.flatnonzero(np.isfinite(y))
    out = np.zeros(y.size, dtype=bool)
    if known.size < FEWEST or np.unique(y[known]).size < 5:
        return out
    order = known[np.argsort(y[known], kind="stable")]
    v, most = y[order], max(1, int(RARE * known.size / 2))
    for side, sign in ((slice(None), 1), (slice(None, None, -1), -1)):
        up, rows = sign * v[side], order[side]  # the far ones, if there are any, come last
        gap = up[-most:] - up[-most - 1:-1]
        wide = up[-most - 1:-1] - up[0]
        first = np.flatnonzero((gap >= FAR * wide) & (wide > 0))
        if first.size:
            out[rows[up.size - most + first[0]:]] = True
    return out


def off_its_course(y: np.ndarray, unit: np.ndarray, when: np.ndarray) -> np.ndarray:
    """Which values of a panel lie far from those around them of the same unit?"""
    out = np.zeros(y.size, dtype=bool)
    rows = np.flatnonzero(np.isfinite(y) & np.isfinite(when) & (unit >= 0))
    rows = rows[np.lexsort((when[rows], unit[rows]))]
    if rows.size < FEWEST:
        return out
    u, t, e = unit[rows], pd.Series(when[rows]), pd.Series(y[rows])
    if (np.diff(u) == 0)[np.diff(when[rows]) == 0].any():  # several rows of a unit at one time
        return out
    shared = (e - e.groupby(u).transform("median")).groupby(t).agg(["median", "size"])
    e = (e - t.map(shared["median"].where(shared["size"] >= TOGETHER, 0.0))).to_numpy()
    change = pd.Series(np.where(np.diff(u) == 0, np.abs(np.diff(e)), np.nan))
    usual = change.groupby(u[1:]).median() / GAUSS
    moves = usual[usual > 0]
    if moves.size < usual.size / 2:
        return out
    step = np.maximum(usual.reindex(u).to_numpy(), float(moves.median()))
    near = np.full((e.size, 2 * NEXT), np.nan)  # the values before it, and those after it
    for j in range(1, min(NEXT, e.size - 1) + 1):
        same = u[j:] == u[:-j]
        near[j:, j - 1] = np.where(same, e[:-j], np.nan)
        near[:-j, NEXT + j - 1] = np.where(same, e[j:], np.nan)
    before, after = (e - _median(near[:, k], -1)[:, 0] for k in (slice(NEXT), slice(NEXT, None)))
    before, after = np.where(np.isnan(before), after, before), np.where(
        np.isnan(after), before, after)
    wide = np.fmax.reduce(near, axis=1) - np.fmin.reduce(near, axis=1)
    far = np.sign(before) * np.sign(after) * np.minimum(
        np.abs(before), np.abs(after)) >= np.maximum(ODD * step, FAR * wide)
    at, n = np.unique(when[rows[far]], return_counts=True)
    odd = rows[far][np.isin(when[rows[far]], at[n == 1])]
    out[odd] = odd.size <= max(1, RARE * rows.size)
    return out
