"""Columns that were computed from an amount and another column.

A minimum wage as a share of the median wage goes up whenever the wage does, by definition, and is
no outcome of it. The same holds for what was sold in money where the price is the treatment.
"""

from __future__ import annotations

import numpy as np

from natex.sweep.derived import FEW, _computed, _step, raw


def _made_of_two(c, a, b, steps: tuple[float, float, float]) -> tuple[bool, str] | None:
    """How ``c`` was computed from ``a`` and ``b``, with places for their names, and whether it was
    from the digits that the table shows. ``steps``: to what the three were rounded."""
    ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(c)
    n = int(ok.sum())
    if n < FEW or n < 0.95 * np.isfinite(c).sum():
        return None
    some = np.unique(np.linspace(0, n - 1, 200).astype(int))  # nearly all triples fail on these
    c, a, b = c[ok], a[ok], b[ok]
    for words, f in (("{a} divided by {b}", lambda x, y: x / y), ("{a} times {b}", np.multiply),
                     ("{b} divided by {a}", lambda x, y: y / x)):
        def fits(part, rounded: bool, f=f) -> bool:
            x, y = a[part], b[part]
            with np.errstate(all="ignore"):
                z = f(x, y)
                blur = np.zeros_like(z) if not rounded else (
                    np.abs(f(x + steps[1] / 2, y) - z) + np.abs(f(x, y + steps[2] / 2) - z))
            # what was computed from the digits in the table is half a rounding step away at most
            return bool(np.isfinite(z).all()) and _computed(
                c[part], z, blur, steps[0] * (1 if rounded else 0.55))

        for rounded in (False, True):
            if fits(some, rounded) and fits(slice(None), rounded):
                return not rounded, words
    return None


def _may_be_made_of(values: dict[str, np.ndarray], a: str) -> list[tuple[str, str]]:
    """The pairs (c, b) of columns for which c may be a times or divided by b. With logarithms that
    is a correlation, and all pairs of a wide table take a moment."""
    known = np.flatnonzero(np.isfinite(values[a]) & (values[a] != 0))
    some = known[np.unique(np.linspace(0, known.size - 1, 400).astype(int))]
    with np.errstate(all="ignore"):
        logs = np.log(np.abs(np.column_stack([x[some] for x in values.values()])))
        own = np.log(np.abs(values[a][some]))[:, None]
    here = np.isfinite(logs)
    y, m = np.where(here, logs, 0.0), here.astype(float)
    n, near = m.T @ m, np.zeros((m.shape[1],) * 2, dtype=bool)
    for x in (np.where(here, logs - own, 0.0), np.where(here, logs + own, 0.0)):
        with np.errstate(all="ignore"):
            both = x.T @ y / n - (x.T @ m) * (m.T @ y) / n**2
            spread = ((x * x).T @ m / n - ((x.T @ m) / n) ** 2) * (
                m.T @ (y * y) / n - ((m.T @ y) / n) ** 2)
            near |= (n >= FEW) & (np.abs(both) > 0.98 * np.sqrt(spread))
    keys = list(values)
    return [(keys[i], keys[j]) for i, j in zip(*np.nonzero(near), strict=True) if i != j]


def computed_from(amounts: list, numbers: list) -> dict[str, str]:
    """Columns that were computed from an amount and another column, such as a minimum wage as a
    share of the median wage: whatever the amount does, they change by definition.

    Each of the three may follow from the other two: sales are price times number, and the number is
    sales divided by price. Then it is the one that the digits in the table give exactly, of several
    such ones that with more digits for its spread, or else the last one in the table. Sums are left
    alone: of a price with a tax and one without it nobody can say which was computed."""
    values = {v.key: raw(v) for v in numbers}
    keys, source = list(values), {v.key: v.source for v in numbers}
    step = {k: _step(x[np.isfinite(x)]) for k, x in values.items()}
    ways = []
    for a in (a.key for a in amounts if a.key in values):
        for c, b in _may_be_made_of(values, a):
            if len({source[k] for k in (a, b, c)}) < 3:
                continue
            made = _made_of_two(values[c], values[a], values[b], (step[c], step[a], step[b]))
            if made is not None:
                order = step[c] / np.nanstd(values[c]) if made[0] else -keys.index(c)
                ways.append((not made[0], order, c, {a, b, c}, made[1].format(a=a, b=b)))
    out, done = {}, []
    for _, _, c, three, words in sorted(ways, key=lambda w: w[:2]):
        if three not in done:
            out.setdefault(c, words)
            done.append(three)
    return out
