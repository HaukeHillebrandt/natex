"""Tables whose rows are cells: one row for every week, firm and city, with a number in it.

Downloads of dashboards and statistical offices look like this. Which rows exist then says how the
table was made, and nothing happened when a new kind of row begins.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

import numpy as np
import pandas as pd

CROSSED = 10.0  # pairs of rows that would share all their names by luck, where hardly any do
MOST_NAMES = 5  # of a row: twenty yes/no answers name most people too
_TOTAL = re.compile(  # "All", "All labs", "Total (US)"; "all or most" and "all others" are none
    r"^(?:(?:all|total|overall|everyone|everybody|world|sum)(?: \([^)]*\))?"
    r"|(?:all|total) (?:people|(?!other|rest)[\w-]*[^\Ws]s))$", re.IGNORECASE)
_SCALE = re.compile(  # "some of it", but not "some college"
    r"^(?:none|never|some|most|few|a few|a little|rarely|sometimes|often)(?: (?:of|the) .*)?$",
    re.IGNORECASE)


def _join(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """One id for every pair of ids that occurs."""
    pair = a.astype(np.int64) * (int(b.max()) + 1) + b
    return np.unique(pair, return_inverse=True)[1].ravel().astype(np.int32)


def _repeats(ids: np.ndarray) -> int:
    """How many rows have the id of an earlier row?"""
    return ids.size - int(ids.max()) - 1


def find_cells(names: Mapping[str, np.ndarray]) -> tuple[str, ...]:
    """The columns that together name each row of a cross table; empty if rows are events.

    ``names`` holds an id per row for every column that could be one, those that are needed least
    first. In a list of events or people some rows share the same day, city and kind by chance
    (the birthday problem). Hardly any do in a cross table, although by the size of its groups
    ``CROSSED`` pairs of rows or more should, and five times as many as there are. More are asked
    for where the names were chosen from many columns.
    """
    ids = {k: v for k, v in names.items() if v.size and v.max() > v.min()}
    if len(ids) < 2:
        return ()
    n = next(iter(ids.values())).size
    few = 0.002 * n
    later = [np.zeros(n, dtype=np.int32)]  # all names after the k-th from the end
    for v in reversed(ids.values()):
        later.append(_join(later[-1], v))
    if _repeats(later.pop()) > few:
        return ()
    code, repeats = np.zeros(n, dtype=np.int32), 0
    for name in list(ids):
        rest = _join(code, later.pop())
        if _repeats(rest) <= few:
            del ids[name]
            repeats = _repeats(rest)
        else:
            code = _join(code, ids[name])
    if not 2 <= len(ids) <= MOST_NAMES:
        return ()
    alike = np.prod([float(((np.bincount(v) / n) ** 2).sum()) for v in ids.values()])
    enough = max(CROSSED + len(ids) * np.log(len(names) / len(ids)), 5 * repeats)
    return tuple(ids) if n * (n - 1) / 2 * alike >= enough else ()


def total_rows(
    key: pd.Series, others: np.ndarray, measures: list[np.ndarray]
) -> tuple[str, np.ndarray] | None:
    """(name, rows) of the value of ``key`` that is the sum of the others, such as "All labs".

    ``others`` numbers the combinations of all other names. In nine of ten combinations that hold
    at least two parts the row has to be their sum, within 1%. A name that says so is believed
    without a sum: shares do not add up. Between "none" and "some", "all" is an answer.
    """
    label = key.astype(object).where(key.notna(), "")
    codes, levels = pd.factorize(label)
    size = np.bincount(codes)
    scale = any(_SCALE.match(str(v).strip()) for v in levels)
    for c in np.argsort(-size, kind="stable")[:50]:
        mine = codes == c
        if size[c] < 5 or levels.size < 3:
            continue
        if not scale and _TOTAL.match(str(levels[c]).strip()):
            return str(levels[c]), mine
        for y in measures:
            ok = np.isfinite(y)
            part = np.bincount(others[ok & ~mine], y[ok & ~mine], others.max() + 1)
            parts = np.bincount(others[ok & ~mine & (y != 0)], minlength=others.max() + 1)
            row = np.flatnonzero(ok & mine & (parts[others] >= 2))
            if row.size >= max(5, 0.2 * size[c]) and np.mean(
                    np.abs(part[others[row]] - y[row]) <= 0.01 * np.abs(y[row])) >= 0.9:
                return str(levels[c]), mine
    return None
