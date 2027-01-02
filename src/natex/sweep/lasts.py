"""Is a jump still there later on? Who reads that something jumped in 2020 takes it for lasting."""

from __future__ import annotations

import numpy as np

from natex.data.parse import tells_age
from natex.sweep.breaks import LAST
from natex.sweep.columns import ColumnTable
from natex.sweep.findings import Finding
from natex.sweep.nearest import steps_of

MOST = 0.5  # of a jump: with less of it left most is gone
CLEAR = 3.5  # standard errors between what was there first and what is left: all ends are tried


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
    """When most of a jump was gone again, in the words of the running variable, or "".

    What is left of a jump is how far the values lie from where the time before was heading. That is
    carried on no further than it is known. The time after the jump is cut in two where both parts
    differ most, and most of it is gone if the later part has less than half of what the earlier
    one has, by more than chance would do somewhere. And the table has to show it: a series that
    only grows slower does not go back."""
    t, r = f.test, table[f.test.running]
    if t.kind != "jump" or t.design not in ("its", "did") or r.kind != "time" or (
            tells_age(r.key) or not np.isfinite(f.effect.estimate)):
        return ""
    s = steps_of(table, f, t)
    if s is None:
        return ""
    u, sign = s.center - t.cutoff, np.sign(f.effect.estimate)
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
    n, first = after.size, np.arange(LAST, after.size - LAST + 1)  # periods of the earlier part

    def parts(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The averages of both parts, for every place where one may end."""
        total = np.cumsum(v)
        return total[first - 1] / first, (total[-1] - total[first - 1]) / (n - first)

    was, left = parts(sign * (s.y[after] - np.polyval(line, u[after])))
    high, low = parts(sign * s.y[after])
    early, late = parts(u[after])
    error = np.sqrt(spread * (1 / first + 1 / (n - first) + (late - early) ** 2 / wide))
    error = np.maximum(error, 1e-9 * np.ptp(s.y))  # numbers without any noise
    k = int(np.argmax((was - left) / error))
    if not (left[k] < MOST * was[k] and high[k] - low[k] > MOST * was[k]
            and was[k] - left[k] > CLEAR * error[k]):
        return ""
    f.evidence["gone"] = float(s.start[after[first[k]]])
    when = r.show(f.evidence["gone"])
    return "" if r.show(t.cutoff) == when else when
