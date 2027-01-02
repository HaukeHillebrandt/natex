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
    r"^(?:(?:all|(?:grand )?total|overall|everyone|everybody|world(?:wide)?|global|sum)"
    r"(?: \([^)]*\))?"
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


def _last_digit(x: np.ndarray) -> float:
    """What the numbers are multiples of: 0.1 for 3.4 and 12.0, 1000 for 14,000."""
    x = np.abs(x[np.isfinite(x)])
    return next((10.0**-d for d in range(-9, 10) if np.all(np.abs(x - np.round(x, d)) <= 1e-9 * (
        1 + x))), 0.0)


def _adds_up(y: np.ndarray, others: np.ndarray, mine: np.ndarray, named: bool) -> str | None:
    """Are the numbers of these rows the "total" of all other rows that share the same other names,
    or their "average"? None if they are neither.

    Of three towns with 100, 200 and 300 people the third is no total, though the numbers add up,
    roughly, every year. So with two or three parts it has to be right to the last digit, and with
    more within 1%. Where the name says it (``named``), it is enough that the row is never less than
    a part of it, or lies between the parts: shares do not add up, and some parts may be missing.
    """
    ok = np.isfinite(y)
    size, part = others.max() + 1, ok & ~mine & (y != 0)
    parts, total = (
        np.bincount(others[part], minlength=size),
        np.bincount(others[part], y[part], size),
    )
    low, high = np.full(size, np.inf), np.full(size, -np.inf)
    np.minimum.at(low, others[part], y[part])
    np.maximum.at(high, others[part], y[part])
    row = np.flatnonzero(ok & mine & (parts[others] >= 2))
    if row.size < max(5, 0.2 * mine.sum()):
        return None
    at, own = others[row], y[row]
    if named and min(own.min(), low[at].min()) >= 0 and np.mean(own >= 0.99 * high[at]) >= 0.8:
        return "total"
    if named and np.mean((own >= low[at]) & (own <= high[at])) >= 0.8:
        return "average"
    if np.unique(own).size < 5:  # three, one and two rooms in every year
        return None
    digit = max(_last_digit(own), _last_digit(y[part]))
    slack = np.maximum(0.51 * digit * (parts[at] + 1), 1e-9 * np.abs(own))
    off = np.abs(total[at] - own)
    if np.mean(off <= slack) >= 0.75 or np.median(parts[at]) >= 4 and np.mean(  # a part is missing
            off <= 0.01 * np.abs(own)) >= 0.9:
        return "total"
    wide = high[at] - low[at] > 20 * digit  # else many numbers lie in the middle
    exact = np.abs(total[at] / parts[at] - own) <= np.maximum(1.01 * digit, 1e-9 * np.abs(own))
    return "average" if wide.mean() >= 0.9 and exact.mean() >= 0.75 else None


def total_rows(
    key: pd.Series, others: np.ndarray, measures: list[np.ndarray]
) -> tuple[str, np.ndarray, str] | None:
    """(name, rows, what they are) of the value of ``key`` that is the "total" of the others, or
    their "average", such as "All labs".

    ``others`` numbers the combinations of all other names. In most combinations that hold at least
    two parts the row has to be their sum or their average. A name that says so is not believed
    without a look at the numbers. Between "none" and "some", "all" is an answer.
    """
    label = key.astype(object).where(key.notna(), "")
    codes, levels = pd.factorize(label)
    size = np.bincount(codes)
    if levels.size < 3 or not measures:
        return None
    said = np.array([bool(_TOTAL.match(str(v).strip())) for v in levels])
    if any(_SCALE.match(str(v).strip()) for v in levels):
        said[:] = False
    big = sum(np.bincount(codes, np.nan_to_num(np.abs(y)) / max(np.nansum(np.abs(y)), 1e-300))
              for y in measures)
    step = max(1, min(codes.size // 50_000, int(others.max(initial=0)) // 200))
    some = others % step == 0  # of a large table every tenth day will do
    for c in np.lexsort((-big, ~said))[:50]:  # what is called a total first, then the largest
        mine = codes == c
        for y in measures if size[c] >= 5 else []:
            if what := _adds_up(y[some], others[some], mine[some], bool(said[c])):
                return str(levels[c]), mine, what
    return None
