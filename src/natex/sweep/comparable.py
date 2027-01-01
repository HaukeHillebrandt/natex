"""Has a group anybody to be compared with?

The others show what would have happened to a group. They cannot where the outcome never occurs
among them: that no picture was ever described with a data set of texts, neither before a date nor
after it, says nothing about texts. Nor can they where their numbers are in other units: a plant
that is measured in watts always gains more than one that is measured in megawatts. What is left
in both cases is the group's own series.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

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
    return ""


def unanswerable(table: ColumnTable, job: Job) -> dict[str, str]:
    """Outcomes of a job that are measured in several units, each with the reason why their
    average means nothing."""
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
    return out
