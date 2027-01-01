"""Has a group anybody to be compared with?

The others show what would have happened to a group. They cannot where the outcome never occurs
among them: that no picture was ever described with a data set of texts, neither before a date nor
after it, says nothing about texts. Nor can they where their numbers are in other units: a plant
that is measured in watts always gains more than one that is measured in megawatts. Nor can they
where all of them are parts of one whole: what one kind of chip gains in market share the others
lose, whoever caused it. What is left in all three cases is the group's own series.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from natex.data.parse import name_words

if TYPE_CHECKING:
    from natex.sweep.columns import ColumnTable, Variable
    from natex.sweep.designs import Job

FEW = 3  # rows have to differ from all others before something varies
RARE = 0.005  # or that share of the rows
UNIT = {"unit", "units", "uom", "metric", "metrics", "measure", "measures", "measurement"}
MOST_UNITS = 12  # towns are many, units of measurement are few
NAMED_APART = 3.0  # a column with such a name has to show it a little,
GAP_BETWEEN = 10.0  # two groups without a common value more, if their medians are that far apart,
FAR_APART = 100.0  # and medians this far apart say it alone. Such a column
TELLS = 0.7  # also explains that share of how far the values are apart
SAME, MOST = 0.01, 0.9  # parts of a whole add up to the same but for this share, in most periods,
# and their sum moves by no more than this share of what independent parts would do
SUM_MOVES = 0.05
FEWEST_SUMS = 6  # periods, at least,
AGAIN = 3  # and so many for a part, on average
STILL = 1e-6  # of the squares: numbers that move less than this do not move at all


def stays(y: np.ndarray, rare: float = 0.0) -> bool:
    """Is there (almost) only one value?"""
    y = y[np.isfinite(y)]
    if y.size <= FEW:
        return True
    usual = np.partition(y, y.size // 2)[y.size // 2]  # nearly all have it, so the middle one does
    return bool((y != usual).sum() < max(FEW, rare * y.size))


def measured_by(table: ColumnTable, v: Variable) -> str | None:
    """The column that says in which unit the plain numbers of ``v`` are measured, if one does."""
    if v.key not in table.unit_names:
        table.unit_names[v.key] = _measured_by(table, v)
    return table.unit_names[v.key]


def _measured_by(table: ColumnTable, v: Variable) -> str | None:
    if v.kind != "numeric" or v.transform == "log10" or v.base is not None:
        return None
    best, most = None, (False, TELLS)
    for column, labels in table.categories.items():
        if column == v.source or table.panel is not None and column == table.panel.unit:
            continue
        ok = (v.values > 0) & np.array([q is not None for q in labels])
        names, which = np.unique(labels[ok].astype(str), return_inverse=True)
        if not 2 <= names.size <= MOST_UNITS or ok.sum() < 0.9 * np.isfinite(v.values).sum():
            continue
        groups = [v.values[ok][which == i] for i in range(names.size)]
        groups = sorted((q for q in groups if q.size >= 5), key=np.median)
        if len(groups) < 2:
            continue
        middle = np.array([np.median(q) for q in groups])
        between = any(low.max() < high.min() and b >= GAP_BETWEEN * a for low, high, a, b in zip(
            groups, groups[1:], middle, middle[1:], strict=False))
        named = bool(name_words(column) & UNIT) and middle[-1] >= NAMED_APART * middle[0]
        y = np.log(np.concatenate(groups))
        inside = sum(q.size * np.var(np.log(q)) for q in groups)
        tells = 1 - inside / (y.size * np.var(y)) if np.ptp(y) > 0 else 0.0  # of all differences
        if (named or between or middle[-1] > FAR_APART * middle[0]) and (named, tells) > most:
            best, most = column, (named, tells)
    return best


def whole(table: ColumnTable, running: str, column: str, v: Variable) -> float | None:
    """What the values of ``v`` of all groups in ``column`` add up to at every value of
    ``running``, if that is always the same: then they are parts of a whole. Where a table has
    shares of a whole for every country, each country counts by itself, and what holds for every
    kind of chip also holds for all kinds of one maker."""
    found = _wholes_of(table, running, v)
    if any(_belong(table, each, column) for _, each, _ in found):
        return None  # each has wholes of its own
    return next((total for part, _, total in found if part == column or _belong(
        table, part, column)), None)


def _wholes_of(table: ColumnTable, running: str, v: Variable) -> list[tuple[str, str, float]]:
    if (running, v.key) not in table.wholes:
        table.wholes[running, v.key] = _wholes(table, running, v)
    return table.wholes[running, v.key]


def _belong(table: ColumnTable, part: str, to: str) -> bool:
    """Does every one of these belong to one of those?"""
    if part not in table.units or to not in table.units:
        return False
    part, to = table.units[part], table.units[to]
    known = (part >= 0) & (to >= 0)
    return np.unique(np.column_stack([part, to])[known], axis=0).shape[0] == np.unique(
        part[known]).size


def _wholes(table: ColumnTable, running: str, v: Variable) -> list[tuple[str, str, float]]:
    """The columns that name the parts of a whole, the one whose every value has a whole of its own
    (none: empty), and what the parts add up to."""
    if v.kind != "numeric" or v.base is not None:
        return []
    y = v.values + (0.0 if v.taken is None else v.taken)
    y, x = 10.0**y if v.transform == "log10" else y, table[running].values
    ok = np.isfinite(y) & np.isfinite(x)
    if ok.sum() < 2 * FEWEST_SUMS:
        return []
    y, at, out = y[ok], pd.factorize(x[ok])[0], []
    names = {c: ids[ok] for c, ids in table.units.items() if c not in (v.source, running)}
    parts = names | {b.source: np.nan_to_num(b.values[ok], nan=-1).astype(int)
                     for b in table.of_kind("binary") if b.source not in table.units}
    for other, ids in {**names, "": None}.items():  # of each country by itself, or all of a period
        if ids is not None and (ids.max() < 1 or ids.min() < 0):
            continue
        cell = pd.factorize(at if ids is None else at * (int(ids.max()) + 1) + ids)[0]
        size = np.bincount(cell)
        full = size >= 2
        if full.sum() < FEWEST_SUMS or full.mean() < MOST:
            continue
        total = np.bincount(cell, y)
        usual = float(np.median(total[full]))
        same = full & (np.abs(total - usual) <= SAME * abs(usual))
        if usual <= 0 or same.sum() < MOST * full.sum():
            continue
        rows = same[cell]
        apart = float(np.var(total[same]) * same.sum())
        for name, part in parts.items():
            kind = part if ids is None else part * (int(ids.max()) + 1) + ids
            if (
                name != other
                and (part >= 0).all()
                and _move(y[rows], cell[rows], kind[rows], apart)
            ):
                out.append((name, other, usual))
    return out


def _move(y: np.ndarray, cell: np.ndarray, kind: np.ndarray, apart: float) -> bool:
    """Do the parts change, far more than their sums do? Every part has one number per period, and
    is there again in the next ones."""
    which = np.unique(kind, return_inverse=True)[1]
    often = np.bincount(which)
    if often.size < 2 or often.size > y.size / AGAIN or np.unique(
            np.column_stack([cell, kind]), axis=0).shape[0] < MOST * y.size:
        return False
    own = y - (np.bincount(which, y) / often)[which]
    moves = float((own**2).sum())  # what the sums would do if nothing tied the parts
    return moves > STILL * float((y**2).sum()) and apart <= SUM_MOVES * moves


def one_unit(table: ColumnTable, column: str, rows: np.ndarray) -> bool:
    """Do all these rows belong to one group of ``column``?"""
    return len({q for q in table.labels(column)[rows] if q is not None}) == 1


def nobody_else(table: ColumnTable, running: str, group: str, target: str) -> str:
    """Why there is nobody a group can be compared with; empty if there is somebody."""
    v, g, x = table[target], table[group].values, table[running].values
    known = v.values[np.isfinite(x) & (g == 0) & np.isfinite(v.values)]
    rows = f"other {table.rows_are}"
    if known.size and stays(known, RARE):
        if v.kind != "binary":
            return f"{v.key} hardly ever changes among all {rows}"
        has = f"report {v.source}" if v.transform == "reported" else f"have {v.key}"
        return f"{'nearly ' * bool(known.min() < known.max())}all {rows} {has}" if (
            known.mean() > 0.5) else f"{'hardly any' if known.any() else 'no'} {rows} {has}"
    column = measured_by(table, v)
    if column is not None and table[group].source == column and one_unit(
            table, column, g == 1):
        return f"{column} says that all {rows} are measured in other units"
    if (total := whole(table, running, table[group].source, v)) is not None:
        return _parts(v, table[group].source, total)
    return ""


ADDS_UP, TRADE = "always add up to", ", so what one gains the others lose"


def _parts(v: Variable, column: str, total: float) -> str:
    return f"the values of {v.key} for every {column} {ADDS_UP} {total:.4g}{TRADE}"


def parts_notes(reasons: Iterable[str]) -> list[str]:
    """What to say about parts of a whole, given why some questions had no answer."""
    found = dict.fromkeys(r.partition(": ")[0].removesuffix(TRADE) for r in reasons if ADDS_UP in r)
    return [f"{what}{TRADE}: each of them was only compared with its own past" for what in found]


def unanswerable(table: ColumnTable, job: Job) -> dict[str, str]:
    """Outcomes of a job that are measured in several units, each with the reason why their
    average means nothing, and those of a search for groups that are parts of a whole."""
    if job.design == "subset":
        sums = {k: whole(table, job.running, job.unit, table[k]) for k in job.targets if k in table}
        return {k: f"{_parts(table[k], job.unit, total)}: no group of them can be compared with "
                   "the rest" for k, total in sums.items() if total is not None}
    if job.design not in ("its", "rd", "did", "waves", "within"):
        return {}
    flags = [table[g].values for g in (*job.groups, *([job.group] if job.group else ()))]
    parts = [g == 1 for g in flags] if job.design == "within" else [
        np.isfinite(g) for g in flags] or [np.ones(table.n, dtype=bool)]
    out, along = {}, measured_by(table, table[job.running])
    if along is not None and not all(one_unit(table, along, rows) for rows in parts):
        why = f"{job.running} is measured in several units, as {along} says"
        return dict.fromkeys(job.targets, why)
    for key in job.targets:
        column = measured_by(table, table[key]) if key in table else None
        if column is None or job.design == "did" and table[job.group].source == column and (
                one_unit(table, column, flags[0] == 1)):
            continue  # one unit alone: see ``nobody_else``
        if not all(one_unit(table, column, rows) for rows in parts):
            out[key] = f"{key} is measured in several units, as {column} says"
    if job.design in ("its", "rd"):
        for key in job.targets:
            if key in table and key not in out and (parts_of := _all_parts(
                    table, job.running, table[key])):
                out[key] = f"{parts_of}: the average of all only says how many there are"
    return out


def _all_parts(table: ColumnTable, running: str, v: Variable) -> str:
    """Are these the parts of a whole, or of one whole per country, and which?"""
    return next((_parts(v, part, total).removesuffix(TRADE)
                 for part, _, total in _wholes_of(table, running, v)), "")
