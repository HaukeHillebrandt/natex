"""Units of a panel that come and go are followed one by one.

A cheap new city lowers the average rent, but no rent fell. So every value is held against the
usual level of its unit, and the average of what is left is the course of a group.

What is usual depends on how the values move. Where every year is new, the average of all years
tells it best. A firm that wanders is another matter: one that grew for ten years and closes lies
far above its own average by then, and without it the average of its group falls on that day, though
nobody else has changed. What can be known there is how those units changed that were there before
and after. Between the two lies every share of its last value that a value may keep. That share is
estimated from the units themselves, and generalised least squares with such errors give the course
of every group: with a share of 0 the first answer, and close to 1 the second one.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve

ROUNDS = 200  # of taking turns between levels and courses
LONGEST = 720  # periods: beyond that the equations take too long, and the first answer has to do
MOST = 0.99  # of its last value that a value keeps
LEAST = 0.1  # below that both answers are the same
BLOCK = 4000  # units at a time


def _in_turns(y: np.ndarray, u: np.ndarray, cell: np.ndarray, size: np.ndarray, n: np.ndarray
              ) -> tuple[np.ndarray, np.ndarray]:
    """Level of every unit and course of every group if every period is new."""
    level, scale = np.zeros(size.size), float(y.std())
    for _ in range(ROUNDS):
        course = np.bincount(cell, y - level[u], n.size) / np.maximum(n, 1)
        new = np.bincount(u, y - course[cell]) / size
        moved, level = float(np.abs(new - level).max()), new
        if moved <= 1e-6 * scale:
            break
    return level, np.bincount(cell, y - level[u], n.size) / np.maximum(n, 1)


def share_kept(left: np.ndarray, u: np.ndarray, period: np.ndarray) -> float:
    """Which share of what was left of its last value does a value keep? ``left`` is sorted by
    unit and period. Its level takes something of every unit away, the more the shorter it is."""
    next_to = (u[1:] == u[:-1]) & (period[1:] == period[:-1] + 1)
    a, b = left[:-1][next_to], left[1:][next_to]
    total = float(np.sqrt((a @ a) * (b @ b)))
    if a.size < 10 or not total > 0:
        return 0.0
    size = np.bincount(u)
    rho = float(a @ b) / total
    return float(np.clip(rho + (1 + 3 * rho) * size.size / size.sum(), 0.0, MOST))


def _together(y: np.ndarray, u: np.ndarray, cell: np.ndarray, period: np.ndarray, rho: float,
              cells: int) -> np.ndarray | None:
    """The course of every group if a value keeps the share ``rho`` of the last one. One value per
    unit and period, sorted by both."""
    new = np.r_[True, u[1:] != u[:-1]]
    kept = np.where(new, 0.0, rho ** np.r_[1, np.maximum(np.diff(period), 1)])
    unit = 1 / np.sqrt(np.where(new, 1 / (1 - rho**2), (1 - kept**2) / (1 - rho**2)))
    before = np.r_[0, np.arange(y.size - 1)]  # the last value of the same unit
    z, mine, last = unit * (y - kept * y[before]), unit, unit * kept
    along = mine - last  # how much of the level of its unit is in every equation
    square, right = np.zeros((cells, cells)), np.zeros(cells)
    at, was = cell, cell[before]
    for i, a in ((at, mine), (was, -last)):
        right += np.bincount(i, a * z, cells)
        for j, b in ((at, mine), (was, -last)):
            np.add.at(square, (i, j), a * b)
    for first in range(0, int(u.max()) + 1, BLOCK):  # the levels, which are solved first
        here = slice(*np.searchsorted(u, (first, first + BLOCK)))
        who, size = u[here] - first, np.bincount(u[here] - first, along[here] ** 2)
        both = np.zeros((cells, size.size))
        np.add.at(both, (at[here], who), (along * mine)[here])
        np.add.at(both, (was[here], who), -(along * last)[here])
        square -= (both / size) @ both.T
        right -= both @ (np.bincount(who, (along * z)[here]) / size)
    # a constant is free, and more than one where nobody was there before and after
    square[np.diag_indices(cells)] += 1e-9 * np.trace(square) / cells + 1e-300
    try:
        return solve(square, right, assume_a="pos", check_finite=False)
    except np.linalg.LinAlgError:
        return None


def follow(y: np.ndarray, unit: np.ndarray, t: np.ndarray, side: np.ndarray) -> np.ndarray | None:
    """``y`` such that its average in every period is the course of the group ``side``, or None if
    no unit comes or goes. The average of every group over all its rows stays what it is."""
    u, period = (np.unique(x, return_inverse=True)[1].ravel() for x in (unit, t))
    side = side.astype(int)
    cell = side * (period.max() + 1) + period
    size, n = np.bincount(u), np.bincount(cell)
    pairs, first, which, count = np.unique(
        u * n.size + cell, return_index=True, return_inverse=True, return_counts=True)
    if pairs.size >= 0.995 * size.size * (period.max() + 1):
        return None
    usual = np.bincount(side, y) / np.maximum(np.bincount(side), 1)
    y = y - usual[side]
    level, course = _in_turns(y, u, cell, size, n)
    values = y - level[u]
    if period.max() < LONGEST:
        one = np.bincount(which.ravel(), y) / count  # one value per unit, period and group
        who, when, where = u[first], period[first], cell[first]
        order = np.lexsort((when, who))
        one, who, when, where = one[order], who[order], when[order], where[order]
        rho = share_kept(one - level[who] - course[where], who, when)
        used = np.flatnonzero(n)
        if rho >= LEAST:
            known = _together(one, who, np.searchsorted(used, where), when, rho, used.size)
            if known is not None:
                shift = np.zeros(n.size)
                shift[used] = known - course[used]
                values = values + shift[cell]
    return values + (usual - np.bincount(side, values) / np.maximum(np.bincount(side), 1))[side]
