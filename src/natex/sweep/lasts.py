"""Is a jump still there later on? Who reads that something jumped in 2020 takes it for lasting."""

from __future__ import annotations

import numpy as np

from natex.data.parse import tells_age
from natex.sweep.breaks import LAST
from natex.sweep.columns import ColumnTable
from natex.sweep.findings import Finding
from natex.sweep.nearest import steps_of

MOST = 0.5  # of a jump: with less of it left most is gone


def _line(u: np.ndarray, y: np.ndarray, rho: float) -> tuple:
    """A line through the time before: (line, is there no bend in it, the variance around it, where
    its middle is, and how far its values spread). Neighbours that hang together count for less."""
    line, bent = np.polyfit(u, y, 1), np.polyfit(u - u.mean(), y, 2)
    more = (1 + rho) / (1 - min(rho, 0.9))
    spread = more * ((y - np.polyval(line, u)) ** 2).sum() / (u.size - 2)
    q = (u - u.mean()) ** 2 - ((u - u.mean()) ** 2).mean()
    wide = ((u - u.mean()) ** 2).sum()
    return line, bent[0] ** 2 * (q**2).sum() < 4 * spread, spread, u.mean(), wide


def gone_again(table: ColumnTable, f: Finding) -> str:
    """A sentence if the series goes back later: back to where the time before was heading. That is
    carried on no further than it is known, and only values that cannot be those of a jump that
    stays count. And the table has to show it: a series that only grows slower does not go back."""
    t, r = f.test, table[f.test.running]
    if t.kind != "jump" or t.design not in ("its", "did") or r.kind != "time" or (
            tells_age(r.key) or not np.isfinite(f.effect.estimate)):
        return ""
    s = steps_of(table, f, t)
    if s is None:
        return ""
    u, size = s.center - t.cutoff, f.effect.estimate
    whole = min(-u[0], u[-1])
    for back, reach in ((2 * whole, whole), (whole, whole), (whole, whole / 2),
                        (s.width, min(whole, s.width))):
        before, after = (u < 0) & (-u <= back), (s.start >= t.cutoff) & (u <= reach)
        if before.sum() < 2 * LAST or after.sum() < 2 * LAST:
            return ""
        line, straight, spread, mid, wide = _line(u[before], s.y[before], s.rho)
        if straight:  # the time before, that far back
            break
    after = np.flatnonzero(after)
    left = np.sign(size) * (s.y[after] - np.polyval(line, u[after]))  # what is left of the jump
    few = max(LAST, after.size // 5)
    mean = np.convolve(left, np.ones(few) / few, mode="valid")  # of ``few`` values in a row
    at = np.convolve(u[after], np.ones(few) / few, mode="valid")
    error = np.sqrt(spread * (1 / few + 1 / before.sum() + (at - mid) ** 2 / wide))
    there = f.effect.right if "climb" in f.evidence else s.lines[1][0]  # the level right after
    lower = np.sign(size) * (np.convolve(s.y[after], np.ones(few) / few, mode="valid") - there) < 0
    over = (mean < MOST * abs(size)) & (mean + 2 * error < abs(size)) & lower
    if not over[-1]:
        return ""
    first = int(np.flatnonzero(~over)[-1]) + 1 if not over.all() else 0
    when = r.show(float(s.start[after[first + few - 1]]))
    if r.show(t.cutoff) == when:
        return ""
    f.evidence["gone"] = float(s.start[after[first + few - 1]])
    return f" By {when} most of this was gone again."
