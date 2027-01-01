"""Is a value of some column only a date in other words?

A price index passes 720 once, in April 1978. Whatever jumps there has jumped in April 1978, and
nothing is known about the index. The same holds for everything that grows with time: the number of
users so far, a running number, the record of the day.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from natex.data.parse import tells_age
from natex.sweep.columns import Variable

ONCE = 0.95  # share of the rows on both sides of a value that a date puts on the same side
TO_TELL = 10  # rows on the wrong side of the date show whether it is the date or the value


def turning_day(when: np.ndarray, above: np.ndarray) -> tuple[float, bool]:
    """The date that parts the rows ``above`` a value from the others best, and whether it does
    so for (nearly) all of them: then the value is passed once."""
    order = np.argsort(when, kind="stable")
    t, up = when[order], above[order].astype(float)
    new = np.flatnonzero(t[1:] > t[:-1]) + 1  # the first rows of all dates but the first one
    if not new.size or not 0 < up.sum() < up.size:
        return float("nan"), False
    yes, no = up.sum(), (1 - up).sum()
    early_up, early = np.cumsum(up)[new - 1], np.cumsum(1 - up)[new - 1]
    grows, falls = (np.minimum(early / no, 1 - early_up / yes),
                    np.minimum(early_up / yes, 1 - early / no))
    right = np.maximum(grows, falls)  # for the side that fares worse
    k = int(right.argmax())
    wrong = no - early[k] + early_up[k]
    return float(t[new[k]]), bool(right[k] >= ONCE and min(wrong, up.size - wrong) < TO_TELL)


def dates_of(axes: Iterable[Variable]) -> list[Variable]:
    """Those that say when a row was observed. A date of birth says how old somebody is, and a rule
    can start there."""
    return [a for a in axes if a.kind == "time" and not tells_age(a.key)]
