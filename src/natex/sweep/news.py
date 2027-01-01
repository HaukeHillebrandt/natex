"""News about the table: from some date on a cell is filled in, or somebody knows what nobody knew.

Ten of 35 findings in real tables said that from some date on more rows report something. Two
checkers looked each of them up: the makers of the table had begun to fill in a column, or the
first product came out that has what the column asks for. That is worth telling, and sometimes the
most interesting thing in a table, since people may also have stopped to say something. But it is
no evidence about the world, so it stands in a section of its own and is told in other words:
nobody "causes" a filled cell.
"""

from __future__ import annotations

import numpy as np

from natex.sweep.columns import ColumnTable, Variable
from natex.sweep.designs import ROWS, Test
from natex.sweep.findings import Check, Finding, _over, _where
from natex.sweep.local import local_fit
from natex.words import capitalized

KIND = "one kind of rows"
ALWAYS = 0.98  # of the rows of a kind: such a column is filled in for all of them
MOSTLY = 0.8  # of all other rows: then it is no matter of the kind
GONE = 0.4  # of the change is left among the others, or less: most of it is gone


def filled_in(table: ColumnTable, t: Test) -> Variable | None:
    """The "X is reported" that a question is about, also if it is about the number of such rows."""
    key = t.target.removeprefix(f"{ROWS}: ")
    return table[key] if key in table and table[key].transform == "reported" else None


def tell(table: ColumnTable, f: Finding) -> None:
    """Say it as news about the table: where a column begins or ends, and what the news would need
    to be about the world."""
    t = f.test
    v, r = filled_in(table, t), table[t.running]
    dated = r.kind == "time"
    f.assumption = ("This says something about the world only if the table was kept in the same "
                    f"way {'before and after' if dated else 'on both sides of that value'}.")
    if v is None or not dated or t.kind != "jump" or t.design != "its" or t.between is not None:
        return
    known = np.isfinite(r.values)
    sides = [v.values[known & side] for side in (r.values < t.cutoff, r.values >= t.cutoff)]
    n, k = [s.size for s in sides], [int(s.sum()) for s in sides]
    if 0 not in k:
        return
    rows, where = table.rows_are, _where(r, t)
    does = f"{'begins to report' if k[0] == 0 else 'stops reporting'} {v.source}"
    before, since = (q or "none" for q in k)
    f.headline = f"The table {does} {where}"
    f.sentence = (f"{capitalized(where)} the table {does}: {before} of the {n[0]:,} {rows} before "
                  f"{'has' if k[0] < 2 else 'have'} it, and {since} of the {n[1]:,} since then. "
                  f"{f.sentence}")


def under_what_was_measured(findings: list[Finding], same_time) -> list[Finding]:
    """Where something that was measured breaks for the same rows at the same date, that is the
    story: with a new kind of chip the clocks run faster, and a new column gets its first entries.
    The cell that is filled in from then on is listed under it."""
    left = []
    for n in findings:
        home = next((f for f in findings if n.news and not f.news and f.grade != "weak" and (
            f.test.clear and f.test.design in ("its", "did") and f.test.design == n.test.design
            and (f.test.running, f.test.group) == (n.test.running, n.test.group))
            and same_time(f.test, n.test)), None)
        if home is None:
            left.append(n)
        else:
            home.also = list(dict.fromkeys([*home.also, n.headline, *n.also]))
    return left


def always_there(table: ColumnTable, f: Finding) -> Check | None:
    """Is the cell filled in for all rows of one kind, of which more are listed from then on? A
    project that fills in everything for its own rows looks like a wave of openness.

    Among the rows of that kind nothing can change then, so the question is asked again among the
    others only."""
    t, v, r = f.test, filled_in(table, f.test), table[f.test.running]
    if v is None or t.target not in table or t.kind != "jump" or t.design not in ("its", "did"):
        return None
    x, y = r.values, v.values
    sides = [np.ones(table.n, dtype=bool)] if t.group is None else [
        table[t.group].values == q for q in (1, 0)]

    def change(some: np.ndarray) -> float:
        """The change of the share in ``some`` rows; for a group that of the others is taken off."""
        parts = []
        for side in sides:
            q = some & side & np.isfinite(x) & np.isfinite(y)
            if min((q & (x < t.cutoff)).sum(), (q & (x >= t.cutoff)).sum()) < 6:
                return float("nan")
            h = float(np.abs(x[q] - t.cutoff).max()) * (1 + 1e-9)
            parts.append(local_fit(x[q], y[q], t.cutoff, "jump", bandwidth=h).estimate)
        return parts[0] - (parts[1] if len(parts) > 1 else 0.0)

    whole, best = change(np.ones(table.n, dtype=bool)), None
    for z in (*table.of_kind("binary"), *table.records):
        kind = z.values == 1
        if z.source == v.source or min(kind.sum(), (~kind).sum()) < 12 or (
                np.nanmean(y[kind]) < ALWAYS or np.nanmean(y[~kind]) > MOSTLY):
            continue
        left = _over(change(~kind), whole)
        if left <= GONE and (best is None or left < best[0]):
            best = left, z
    if best is None:
        return None
    z, rows = best[1], table.rows_are
    which = f"that report {z.source}" if z.transform == "reported" else f"with {z.key}"
    return Check(KIND, False, f"it is filled in for all {rows} {which}, and among the other {rows} "
                 f"most of the change is gone: from then on {'more' if whole > 0 else 'fewer'} of "
                 "that kind are listed")
