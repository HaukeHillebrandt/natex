"""Did rows only change their label?

Somebody looks up 800 records that were "unknown", and from then on they are "low", "medium" or
"high". The number of unknown ones drops as clearly as a number can, and nothing happened but in the
table. The sum tells it: what one label loses at a date the others get at the same date, and all
together stay as many as before. That is asked about numbers of rows and about amounts that add up,
for the labels of one column.

Only the periods next to the date are compared. What others gain on average over years is their own
growth. And it has to be much for them, too: among labels that go up and down by more than that all
the time, something will always seem to have arrived.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from difflib import SequenceMatcher

import numpy as np

from natex.data.parse import name_words
from natex.sweep.columns import ColumnTable, Variable
from natex.words import any_of, capitalized, format_number

ARRIVED = 0.75  # of what a label loses, before the others are said to have got it,
TOO_MUCH = 1.5  # and more than that is another story
SAME_TOTAL = 0.1  # all together may change by that share
UNUSUAL = 3.0  # times what the others change by between other periods, half of the time
SIMILAR = 0.6  # of two names, from 0 to 1: "modeling" and "modeling/generation"
STEPS = ((-1, 0), (-1, 1), (-3, 1))  # periods before and after: at once, or within a few of them
MOST_PERIODS = 400  # with more of them every row has a time of its own
ADDS_UP = {"count", "counts", "number", "numbers", "total", "totals", "sum", "amount", "amounts",
           "cases", "deaths", "sales", "visits", "records", "rows", "entries", "quantity"}


@dataclass(frozen=True)
class Moved:
    """What one label lost, or got, and what the others got or lost at the same time."""

    own: float  # change of the label that is looked at
    others: float  # change of those named in ``names``
    names: tuple[str, ...]


def adds_up(v: Variable) -> bool:
    """Is it an amount of which there is a total? Whole numbers, or a name that says so."""
    y = plain(v)
    y = y[np.isfinite(y)]
    return bool(v.kind == "numeric" and v.base is None and v.top is None and y.size and y.min() >= 0
                and (name_words(v.source) & ADDS_UP or (y == np.round(y)).all() and y.max() >= 20))


def plain(v: Variable) -> np.ndarray:
    return 10.0**v.values if v.transform == "log10" else v.values


def moved(table: ColumnTable, group: Variable, x: np.ndarray, amount: np.ndarray,
          edges: np.ndarray, c: float, since: float = np.nan) -> Moved | None:
    """Did the other labels of the column get at ``c`` what the ``group`` lost there, or lose what
    it got? ``amount``: what every row counts for. ``edges`` of the periods. ``since``: where the
    change began, if it took several steps until ``c``."""
    if group.source not in table.categories or table.panel is not None and (
            group.source == table.panel.unit):
        return None
    labels, inside = table.labels(group.source), group.values == 1
    ok = np.isfinite(x) & np.isfinite(amount) & np.array([q is not None for q in labels])
    k = np.searchsorted(edges, x, side="right") - 1
    ok &= (k >= 0) & (k < edges.size - 1)
    names, which = np.unique(np.where(inside, "", labels)[ok].astype(str), return_inverse=True)
    if names.size < 2 or names[0] != "":
        return None
    mine = {str(q) for q in labels[ok & inside]}
    alike = [i for i in range(1, names.size) if any(same_name(names[i], q) for q in mine)]
    shape = names.size, edges.size - 1
    sums = np.bincount(which * shape[1] + k[ok], amount[ok], shape[0] * shape[1]).reshape(shape)
    at = int(np.searchsorted(edges, c + 1e-6, side="right")) - 1
    # the last period as before begins at ``since``, or ends there; NaN is behind all of them
    last = np.searchsorted(edges, [since + 1e-6, since - 1e-6], side="right") - 1 - at
    for before, after in (*STEPS, *((int(k), 0) for k in last if k < -1)):
        a, b = at + before, at + after
        if a < 0 or b >= shape[1]:
            continue
        found = _between(sums, a, b, names, alike, _ordinary(sums, b - a, at))
        if found is not None:
            return found
    return None


def _ordinary(sums: np.ndarray, lag: int, at: int) -> Callable[[np.ndarray], float]:
    """How much the sum of some labels changes over ``lag`` periods, half of the time. Periods
    around the date in question do not count."""
    first = np.arange(sums.shape[1] - lag)
    first = first[(first + lag < at - 3) | (first > at + 1)]

    def usual(rows: np.ndarray) -> float:
        y = sums[rows].sum(axis=0)
        return float(np.median(np.abs(y[first + lag] - y[first]))) if first.size >= 4 else np.inf

    return usual


def _between(sums: np.ndarray, a: int, b: int, names: np.ndarray, alike: list[int],
             usual: Callable[[np.ndarray], float]) -> Moved | None:
    d = sums[:, b] - sums[:, a]
    own, rest = float(d[0]), np.arange(1, names.size)
    if not own or abs(own) <= UNUSUAL * usual(np.array([0])):
        return None

    def got(rows: np.ndarray) -> bool:
        other = d[rows].sum()
        return ARRIVED <= -other / own <= TOO_MUCH and abs(other) > UNUSUAL * usual(rows)

    for i in alike:
        if got(np.array([i])):
            return Moved(own, float(d[i]), (names[i],))
    total = sums.sum(axis=0)
    if got(rest) and abs(total[b] - total[a]) <= SAME_TOTAL * max(total[a], total[b]):
        order = rest[np.argsort(d[rest] * np.sign(own), kind="stable")]
        enough = int(np.argmax(np.cumsum(d[order]) / -own >= ARRIVED)) + 1
        return Moved(own, float(d[order[:enough]].sum()), tuple(names[order[:enough]]))
    return None


def periods(x: np.ndarray, grid: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Edges of the periods of a table: its own ones, or those of a ``grid`` if every row has a
    time of its own."""
    when = np.unique(x[np.isfinite(x)])
    return np.r_[when, when[-1] + 1] if when.size <= MOST_PERIODS else grid(x[np.isfinite(x)])


def in_words(m: Moved, group: str, column: str, what: str) -> tuple[str, str]:
    """(detail of the check, sentence for a finding). ``what`` moved: rows, or an amount."""
    names = f"{column} = {any_of(list(m.names))}"
    lost, gained = (group, names) if m.own < 0 else (names, group)
    gone, came = (m.own, m.others) if m.own < 0 else (m.others, m.own)
    gone, came = format_number(abs(gone)), format_number(abs(came))
    return (f"{gone} left {lost} and {came} arrived in {gained} at the same time: probably they "
            "only got another label",
            f" {capitalized(what)} moved from {lost} to {gained} at that moment: {gone} left the "
            f"one and {came} arrived in the other, while the total stayed almost the same. So this "
            "is probably about how things are labelled.")


def same_name(a: str, b: str) -> bool:
    """Are these two ways of writing one thing, or nearly so?"""
    a, b = a.lower().strip(), b.lower().strip()
    return a != b and (a in b or b in a or SequenceMatcher(None, a, b).ratio() >= SIMILAR)
