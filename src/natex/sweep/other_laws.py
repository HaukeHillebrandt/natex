"""Laws that the same units pass some years apart, each measured without what the others did.

A state that raises its minimum wage and bans unannounced shifts four years later has the effect of
both in every year from then on. Looked at one by one, each law gets a part of the other one's
effect in its number. So laws with units in common are fitted together first: units and periods have
a level of their own, and every law adds its effect. Then each is asked again, with its own course,
checks and p-value, once the effects of the others are taken out of the outcome. What is not there
any more belongs to the others.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pandas as pd

from natex.sweep.columns import ColumnTable
from natex.sweep.designs import Test
from natex.sweep.did import _levels

LAWS = ("policy", "dose")
SHARED = 0.2  # of the units that got a law: so many have to have the other one as well
OWN = 0.1  # of the ups and downs of a law: as much has to be left when the others stay as they are


def _changes(table: ColumnTable, t: Test) -> pd.Series:
    """The first period, as a number, in which each unit that got a law or moved an amount did
    so."""
    d = pd.DataFrame({"u": table.units[t.unit], "t": table[t.running].values,
                      "x": table[t.group].values})
    d = d[d["u"] >= 0].dropna().sort_values(["u", "t"], kind="stable")
    d["t"] = np.unique(d["t"], return_inverse=True)[1]
    return d[d.groupby("u")["x"].diff().fillna(0) != 0].groupby("u")["t"].first()


def _together(table: ColumnTable, laws: list[Test]) -> np.ndarray | None:
    """What every law did, all of them in one regression; None if two of them nearly coincide."""
    t = laws[0]
    d = pd.DataFrame({"u": table.units[t.unit], "t": table[t.running].values,
                      "y": table[t.target].values,
                      **{str(i): table[m.group].values for i, m in enumerate(laws)}})
    cells = d[d["u"] >= 0].dropna().pivot_table(index="u", columns="t", aggfunc="mean")
    use = cells["y"].notna().to_numpy()

    def alone(key: str) -> np.ndarray:
        Z = cells[key].to_numpy()
        a, b = _levels(Z, use)
        return (Z - a[:, None] - b)[use]

    y, X = alone("y"), np.column_stack([alone(str(i)) for i in range(len(laws))])
    for i in range(len(laws)):
        rest = np.delete(X, i, axis=1)
        own = X[:, i] - rest @ np.linalg.lstsq(rest, X[:, i], rcond=None)[0]
        if not own @ own > OWN * (X[:, i] @ X[:, i]):
            return None
    return np.linalg.lstsq(X, y, rcond=None)[0]


def each_alone(table: ColumnTable, events: list, ask: Callable[[ColumnTable, Test], Test]
               ) -> tuple[list, int]:
    """Measure laws of the same units apart from each other, and count those that are none then.
    ``ask`` repeats a test with another table."""
    series: dict[tuple, list] = {}
    for e in events:
        if e.lead.design in LAWS:
            for m in e.members:
                series.setdefault((m.running, m.unit, m.target), []).append((e, m))
    gone = 0
    for found in series.values():
        when = [_changes(table, m) for _, m in found]
        both = [[len(a.index.intersection(b.index)) for b in when] for a in when]
        laws = [i for i in range(len(found)) if any(
            both[i][j] >= SHARED * min(both[i][i], both[j][j]) > 0 and i != j
            for j in range(len(found)))]
        size = _together(table, [found[i][1] for i in laws]) if len(laws) > 1 else None
        if size is None:
            continue
        y, effect = table[found[0][1].target], dict(zip(laws, size, strict=True))
        told = []
        for i in laws:
            e, m = found[i]
            others = [j for j in laws if j != i and both[i][j]]
            rest = y.values - sum(effect[j] * table[found[j][1].group].values for j in others)
            again = ask(replace(table, _along={}, _cycles={}, variables=[
                replace(y, values=rest) if v is y else v for v in table.variables]), m)
            shared = tuple((found[j][1].group, both[i][j], int((when[i] - when[j]).abs().max()))
                           for j in others)
            told.append((again.p_value, e, m, replace(
                again, p_value=m.p_value, q_value=m.q_value, level=m.level, laws_out=shared)))
        best = min(told, key=lambda k: np.nan_to_num(k[0], nan=1.0))
        for p, e, m, now in told:
            stays = p <= 0.05
            if not stays and (best[0] > 0.05 or np.isnan(p)):
                continue  # all stays as it was
            e.members = [now if k is m else k for k in e.members if stays or k is not m]
            if not stays:
                best[1].parts.append(m)
                gone += not e.members
            if e.members:
                e.lead = now if e.lead is m and stays else e.lead if e.lead is not m else min(
                    e.members, key=lambda k: k.p_value)
    return [e for e in events if e.members], gone
