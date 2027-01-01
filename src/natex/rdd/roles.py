"""Which column may play which part in a discontinuity search, and which rows belong together.

A cutoff can only be found along something that was measured before the treatment was
given. Two kinds of columns look like such a running variable and are none: labels (ids,
codes, record numbers), and calendar time, where everything before a date is compared with
everything after it. They are named here, with the reason, so that a report can list what was
not searched.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from natex.data.parse import are_dates, counts_rows, is_code
from natex.sweep.columns import ColumnTable, Variable
from natex.sweep.designs import relations

MIN_UNITS = 10  # fewer groups than this cannot stand in for independent observations
STEADY = 0.5  # share of a column's variation between units from which on it is theirs
WORTH = 1.3  # rows are counted as units only if they tell at least this much less than alone


def is_whole(v: np.ndarray) -> bool:
    return v.size > 0 and bool(np.all(v == np.round(v)))


def not_measured(name: str, values: np.ndarray) -> str | None:
    """Why a numeric column only labels its rows, or None when it measures something."""
    if is_code(name, values):
        return "an identifier: it names the rows and measures nothing"
    return None


def numbers_rows(values: np.ndarray) -> bool:
    """Whether a column may be the number of the row: 1, 2, 3 ... from the first to the last.

    So may the percentiles of a sorted table, and nothing in the numbers tells the two apart.
    The distance to a cutoff counts as well, but it starts below 0, which no number of a row
    does.
    """
    return bool(counts_rows(values) and values[0] >= 0 and np.unique(values).size == values.size)


def variable(table: ColumnTable, frame: pd.DataFrame, name: str) -> Variable:
    """The scannable form of a numeric column, also when the table reader skipped it."""
    if name in table:
        found = table[name]
        if found.kind != "time":
            return found
    values = pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    return Variable(name, name, "numeric", np.where(np.isfinite(values), values, np.nan),
                    "date" if are_dates(values) else "identity")


def copies(variables: list[Variable]) -> dict[str, str]:
    """Rounded or rescaled copies: name of the copy -> name of the variable that is kept."""
    table = ColumnTable(variables[0].values.size, variables, {}, []) if variables else None
    same = set() if table is None else relations(table).same
    same = {(a, b) for a, b in same if not _two_traits(table[a].values, table[b].values)}
    kept: list[Variable] = []
    out: dict[str, str] = {}
    for v in variables:
        finer = next((o for o in variables if o is not v and (o.key, v.key) in same
                      and ((v.key, o.key) not in same or o in kept)), None)
        if finer is None:
            kept.append(v)
        else:
            out[v.key] = out.get(finer.key, finer.key)
    return out


def _two_traits(x: np.ndarray, y: np.ndarray) -> bool:
    """Does nearly every value of ``y`` come with one value of ``x`` alone, but in another order?

    With five rows for each person every income goes with one distance, as every age goes with one
    age group. But a group holds several ages, and a copy in other units keeps the order.
    """
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = np.unique(np.column_stack([x[ok], y[ok]]), axis=0).T  # sorted by x
    if 2 * np.unique(y).size <= y.size or (np.diff(y) >= 0).all() or (np.diff(y) <= 0).all():
        return False
    return bool(stats.spearmanr(x, y)[0] ** 2 <= 0.99999)


def one_measure(x: np.ndarray, y: np.ndarray, above: np.ndarray) -> bool:
    """Do two numbers put the rows in the same order on both sides of a cutoff, like an age
    and a year of birth? A result of the treatment tells the two sides apart and little more."""
    ok = np.isfinite(x) & np.isfinite(y)
    alike = []
    for side in (ok & above, ok & ~above):
        if side.sum() < 10 or np.ptp(x[side]) == 0 or np.ptp(y[side]) == 0:
            return False
        alike.append(float(stats.spearmanr(x[side], y[side])[0]))
    return min(alike) > 0.9 or max(alike) < -0.9


def determined(
    x: np.ndarray, y: np.ndarray, c: float, unit: np.ndarray | None = None, names: bool = False,
) -> bool:
    """Is a column computed from the running variable, like its logarithm, an age group, a
    tax or the distance to the cutoff?

    Neighbours along ``x`` then agree much better than rows five places apart, and there is no
    scatter with which a jump at ``c`` could be compared. Such a column jumps only if it
    changes there more than between any other neighbours, in total and per unit of ``x``.
    ``names`` says that ``y`` holds codes of names: any two of them differ by as much.
    """
    ok = np.isfinite(x) & np.isfinite(y)
    values, at, count = np.unique(x[ok], return_inverse=True, return_counts=True)
    share = count / max(count.sum(), 1)  # a tax of 0 for half of the rows: they have no order
    ok[np.flatnonzero(ok)[(share > max(0.1, 10 / max(values.size, 1)))[at]]] = False
    if unit is not None:  # rows of one unit agree for another reason: take one of each
        rows = np.flatnonzero(ok & (unit >= 0))
        ok = np.zeros(x.size, dtype=bool)
        ok[rows[np.unique(unit[rows], return_index=True)[1]]] = True
    x, y = x[ok], y[ok]
    order = np.lexsort((y, x))
    x, y = x[order], y[order]
    start = np.flatnonzero(np.diff(x, prepend=-np.inf) > 0)
    mixed = np.maximum.reduceat(y, start) > np.minimum.reduceat(y, start) if start.size else start
    repeated = int((np.diff(np.r_[start, x.size]) > 1).sum())
    # each pair once: a value repeated for every row of a school is no news
    once = np.r_[True, (np.diff(x) != 0) | (np.diff(y) != 0)] if x.size else order
    x, y = x[once], y[once]
    n, at = x.size, int((x < c).sum()) - 1
    if n < 20 or not 0 <= at < n - 1:
        return False
    if mixed.sum() > 0.05 * repeated:  # more than rounding at an edge: the ties show the noise
        order = np.lexsort((np.arange(n) * 0.618034 % 1, x))
        x, y = x[order], y[order]
    rank = np.unique(y, return_inverse=True)[1].astype(float)
    near, far = (np.abs(rank[k:] - rank[:-k]) for k in (1, 5))
    change, gap = np.abs(np.diff(y)), np.diff(x)
    if names:
        near, far, change = (np.minimum(v, 1.0) for v in (near, far, change))
    if not 3 * np.mean(near**2) < np.mean(far**2):
        return False
    rate = change / np.where(gap > 0, gap, np.inf)
    return any(v[at] <= 1.1 * np.delete(v, at).max() for v in (change, rate))


def between(ids: np.ndarray, t: np.ndarray) -> float:
    """Share of the variance of ``t`` between groups, corrected for small groups."""
    count = np.bincount(ids)
    mean = np.bincount(ids, t) / count
    groups, n = count.size, t.size
    if groups < 2 or n <= groups:
        return 0.0
    within = float(((t - mean[ids]) ** 2).sum()) / (n - groups)
    across = float((count * (mean - t.mean()) ** 2).sum()) / (groups - 1)
    size = (n - (count**2).sum() / n) / (groups - 1)
    spread = max(across - within, 0.0) / size
    return spread / (spread + within) if spread + within > 0 else 0.0


def _known(ids: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ok = np.isfinite(x) & (ids >= 0)
    return np.unique(ids[ok], return_inverse=True)[1], x[ok]


def _blocks(t: np.ndarray, x: np.ndarray) -> np.ndarray | None:
    """Units of a file that lost their ids: neighbouring rows with one treatment and nearly one x.

    Neighbours in a sorted file are close as well. But there ``x`` runs from one end to the
    other again and again, or the blocks lie no farther apart than the rows within them, or
    ``x`` is the same as next door only because the treatment is.
    """
    ok = np.isfinite(t) & np.isfinite(x)
    if ok.sum() < 40 or not np.ptp(x[ok]) > 0 or not np.ptp(t[ok]) > 0:
        return None
    place, b = stats.rankdata(x[ok]) / ok.sum(), t[ok]  # from 0 to 1, whatever the units of x
    own = place - np.polyval(np.polyfit(b, place, 1), b)
    with np.errstate(divide="ignore", invalid="ignore"):  # NaN for a column that never changes
        if not all(np.corrcoef(v[1:], v[:-1])[0, 1] >= STEADY for v in (own, b)):
            return None
    step = np.diff(place)
    new = (np.diff(b) != 0) | (np.abs(step) > 1 / 8)
    size, width = _stretches(place, new)
    if size.size < MIN_UNITS or not (size > 1).any() or max(
            np.median(_stretches(place, back)[1]) for back in (step < 0, step > 0)) > 0.6:
        return None
    if not np.median(np.abs(step[new])) > 1.1 * np.median(width[size > 1]):
        return None
    ids = np.full(t.size, -1)
    ids[ok] = np.r_[0, np.cumsum(new)]
    return ids


def _stretches(v: np.ndarray, new: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The rows of every stretch of ``v`` between two marks, and from where to where it goes."""
    start = np.r_[0, np.flatnonzero(new) + 1]
    return np.diff(np.r_[start, v.size]), np.maximum.reduceat(v, start) - np.minimum.reduceat(
        v, start)


def evenly_spaced(values: np.ndarray) -> bool:
    """Do most of the sorted values lie one step apart, like points, months of birth, round
    sums or the logarithms of such sums? Those repeat among strangers."""
    bases = (np.e, 10.0) if np.abs(values).max(initial=0) < 300 else ()
    gaps = [np.diff(v) for v in (values, *(base**values for base in bases))]
    with np.errstate(divide="ignore", invalid="ignore"):  # powers of tiny numbers are all 1
        return values.size < 2 or any(
            np.mean(np.abs(g / np.median(g) - 1) < 0.05) >= 0.5 for g in gaps)


def groupings(
    table: ColumnTable, frame: pd.DataFrame, t: np.ndarray, declared: str | None = None,
) -> list[tuple[float, np.ndarray]]:
    """Groups of rows that may be repeated observations of one unit: (how much of the
    treatment's variation lies between them, labels), the likeliest first.

    Ten rows of one school are one school, not ten. The groups are those of the declared
    unit; else the unit of a panel and every column of names or codes.
    """
    if declared is not None and declared in frame.columns:
        return [(1.0, _codes(frame[declared]))]
    known = np.isfinite(t)
    found = [] if table.panel is None else [table.units[table.panel.unit]]
    for name in frame.columns:
        s = frame[name]
        if pd.api.types.is_float_dtype(s) and not is_whole(s.dropna().to_numpy(dtype=float)):
            continue
        ids = _codes(s)
        ok = known & (ids >= 0)
        size = np.bincount(ids[ok]) if ok.any() else np.zeros(1)
        size = size[size > 0]
        if size.size < MIN_UNITS or np.median(size) < 2 or ok.sum() < 0.5 * known.sum():
            continue
        if (not pd.api.types.is_numeric_dtype(s) or _irregular(ids[ok], t[ok])
                or not_measured(name, s.to_numpy(dtype=float, na_value=np.nan)) is not None):
            found.append(ids)
    return sorted(((between(*_known(ids, t)), ids) for ids in found), key=lambda pair: -pair[0])


def loss(ids: np.ndarray, alike: float) -> float:
    """How many rows it takes to learn what one row would tell if all were on their own, when
    the rows with the same label are ``alike`` to that degree (0 to 1)."""
    size = np.unique(ids, return_counts=True)[1]
    return 1 + alike * (float((size**2).sum()) / size.sum() - 1)


def units(
    groups: list[tuple[float, np.ndarray]], t: np.ndarray, xs: list[np.ndarray],
) -> np.ndarray | None:
    """The groups whose rows are one observation along ``xs``, or None for independent rows.

    Either the treatment was given to whole groups. Or groups merely differ in how often they
    are treated, like clinics; that matters only along a variable that hardly moves within
    them. A column that groups the values of a running variable (an age band) is no unit.
    In a file that lost its ids, blocks of neighbouring rows that share treatment and
    position stand in for the units.
    """
    for share, ids in groups:
        ok = ids >= 0
        if (share > STEADY or loss(ids[ok], share) > WORTH and any(
                between(*_known(ids, x)) > STEADY for x in xs)) and not any(
                    _groups_values(ids, x) for x in xs):
            return ids
    return next((ids for ids in (_blocks(t, x) for x in xs) if ids is not None), None)


def steady(x: np.ndarray, unit: np.ndarray | None) -> np.ndarray | None:
    """``x`` with every unit at its mean, when units hardly move along it, else None."""
    if unit is None:
        return None
    ok = np.isfinite(x) & (unit >= 0)
    ids = np.unique(unit[ok], return_inverse=True)[1]
    mean = np.bincount(ids, x[ok]) / np.bincount(ids)
    if not np.var(x[ok] - mean[ids]) < 0.05 * np.var(x[ok]):
        return None
    out = np.full(x.size, np.nan)
    out[ok] = mean[ids]
    return out


def _codes(s: pd.Series) -> np.ndarray:
    return pd.factorize(s, sort=True)[0]


def _irregular(ids: np.ndarray, t: np.ndarray) -> bool:
    """Codes, unlike measurements, say nothing about their neighbours: is the treatment
    constant within a number but unrelated between one number and the next?"""
    dense = np.unique(ids, return_inverse=True)[1]
    mean = np.bincount(dense, t) / np.bincount(dense)
    if np.mean(np.isin(mean, np.unique(t))) < 0.95 or not np.ptp(mean) > 0:
        return False
    return abs(np.corrcoef(mean[1:], mean[:-1])[0, 1]) < 3 / np.sqrt(mean.size)


def _groups_values(ids: np.ndarray, x: np.ndarray) -> bool:
    """Do the groups merely cut ``x`` into separate stretches? Every value of ``x`` then
    belongs to one group; clinics that were founded in the same year are no such groups. Nor
    are people who each have a finely measured score of their own."""
    ok = np.isfinite(x) & (ids >= 0)
    ids, x = ids[ok], x[ok]
    order = np.lexsort((ids, x))
    change, step = np.diff(ids[order]) != 0, np.diff(x[order]) != 0
    groups, values = np.unique(ids).size, np.unique(x)
    return (change.sum() < 1.1 * groups and (change | step).sum() < 1.1 * values.size
            and (groups < 0.9 * values.size or evenly_spaced(values)))
