"""Whole numbers that seldom move: open adverts, staff, branches.

An office has twelve open adverts, and the next day it has twelve again. Two hundred such days are
not two hundred observations. What can be counted are the moves, and a series that moves by two or
three now and then has a largest move somewhere. So the change at a break is compared with the
change at every other date: with how far the usual number of the periods after it lies from that of
the periods before it. (The usual number is the median. What was typed as zero for one day, or is
closed at weekends, has not moved.)

A change stands out in two ways. It is far larger than every other one (the merger of two firms),
or many moves pile up there (the banks that failed in December 1930 went in steps of two to seven,
but within weeks): then they add up to more than the same moves do in any other order. A change
that ends again has two such places, its start and its end.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from natex.sweep.columns import ColumnTable
from natex.sweep.derived import raw
from natex.sweep.designs import Test
from natex.sweep.findings import USUAL, Check

RARELY = 0.5  # of the steps are zero, or more: the number mostly stays the same
FEW = 4.5  # units of one: such a number moves by that without any reason
FAR = 6.3  # times the next largest change: one of them is always the largest (see ``spells``)
WIDTHS = (3, 7, 15, 30)  # periods before and after a date that are compared
ROOM = 3, 15  # steps by which a date that somebody named, and one that was found, may be off
APART = 3  # other dates whose periods do not overlap, or more: less is no comparison
TWICE = 2  # as much as at any other time: some firms grow in leaps
COPIED = 3  # moves that two units share before one of them is taken for a copy of the other
OTHERS = 3  # units that say what everybody did
NEARBY = 1000  # steps on both sides that are put in random order


@dataclass(frozen=True)
class _Moves:
    """The steps of a series, or of some units together, from one period to the next one."""

    when: np.ndarray  # the period in which the number is another one
    own: np.ndarray
    s: np.ndarray  # less what the other units did at the same time, which is no news
    none: bool  # zero is the usual number on one side of the break


@dataclass(frozen=True)
class _Place:
    """How one date compares with all others."""

    far: bool  # no other change is nearly as large
    piled: bool  # the moves add up to more than they do in any other order
    at_once: bool  # it is a step, and not many moves within some periods
    here: float
    other: float  # the next largest change
    as_large: int  # other changes that are as large


def more_than_its_usual_steps(table: ColumnTable, t: Test, effect, rng: np.random.Generator
                              ) -> Check | None:
    """``effect`` is the change that the finding tells. None: this is no such number, or there is
    too little beside that date to compare it with."""
    m, way = _moves(table, t), np.sign(effect.estimate)
    if m is None or not abs(way) == 1 or not _seldom(m, t) or m.none and _back_at_once(m.own):
        return None
    reach = min(t.cutoff_ci[0], t.gap[0]), max(t.cutoff_ci[1], t.gap[1])
    places, widths = [_near(m.when, t.cutoff, reach, ROOM[1])], WIDTHS
    if t.kind == "spell":
        places.append(_near(m.when, t.end, (t.end, t.end), ROOM[0]))
        inside = (m.when >= t.cutoff - 1e-9) & (m.when < t.end - 1e-9)
        widths = (1, *WIDTHS) if inside.sum() < WIDTHS[0] else WIDTHS
    looks = [_look(m.s, at, sign * way, np.concatenate(places), rng, widths)
             for at, sign in zip(places, (1, -1))]
    if None in looks:
        return None
    moved = f"{int((m.s != 0).sum())} of {m.s.size} occasions" + (
        "" if np.array_equal(m.s, m.own) else " besides the steps of most others")
    if all(p.far or p.piled for p in looks):
        least = min(looks, key=lambda p: p.here)
        return Check(USUAL, True, f"the number moved on {moved}, and " + (
            f"no other step is nearly as large as this one ({least.here:,.0f})"
            if all(p.far and p.at_once for p in looks) else "never so much within a short time"))
    p = min((p for p in looks if not (p.far or p.piled)), key=lambda p: p.here)
    what = "the change here" if t.kind == "jump" else "the smaller change at its start or end"
    return Check(USUAL, False, f"the number stays the same most of the time and moved on {moved}; "
                 + ("not at this date" if p.here < 0.5 else
                    f"{p.as_large} other {'change is' if p.as_large == 1 else 'changes are'} as "
                    f"large as {what.replace('change', 'one')} ({p.here:,.0f})" if p.as_large else
                    f"{what} is {p.here:,.0f}, and the next largest is {p.other:,.0f}"
                    if p.other > 0 else "there is no other step to compare with the "
                    f"{p.here:,.0f} here"))


def _near(when: np.ndarray, x: float, reach: tuple[float, float], room: int) -> np.ndarray:
    """The steps at which a break at ``x`` may have happened."""
    room = min(room, when.size // 6)
    i = min(int(np.searchsorted(when, x - 1e-9)), when.size - 1)
    low, high = np.searchsorted(when, [reach[0] - 1e-9, reach[1] + 1e-9])
    low, high = min(low, i - ROOM[0]), max(high, i + ROOM[0] + 1)
    return np.arange(max(low, i - room, 0), min(high, i + room + 1, when.size))


def _seldom(m: _Moves, t: Test) -> bool:
    """Does the number stay as it is most of the time, before the break and after it? Accidents
    are counted anew every day: where they are rare, most days are like the one before."""
    still, after = m.s == 0, (m.when > t.cutoff + 1e-9) & ~(m.when >= t.end - 1e-9)
    before = ~after & (np.abs(m.when - t.cutoff) > 1e-9)
    return bool((~still).any()) and still.mean() >= RARELY and all(
        still[side].mean() >= RARELY for side in (before, after) if side.sum() >= 10)


def _back_at_once(s: np.ndarray) -> bool:
    """Does the number go back right after most of its moves? One outage, and none again."""
    return float(s[1:] @ s[:-1]) <= -0.25 * float(s @ s)


def _moves(table: ColumnTable, t: Test) -> _Moves | None:
    """The steps of the series, or of a few units together, if it is such a number. Each unit is
    followed by itself: that one of them is new, or gone, is no step. Of units that have the same
    numbers on the same dates (the adverts of a town, and those of its only office) one counts,
    unless they hardly ever move: then many are alike by chance, or by law."""
    if t.kind not in ("jump", "spell") or t.target not in table or (
            table[t.target].kind != "numeric"):
        return None
    if not (t.design == "its" and table.series is not None and table[t.running].key == table.series
            or t.design == "did" and table.periods(t.running)):
        return None
    x, y = table[t.running].values, raw(table[t.target])
    unit = table.units[table.panel.unit] if t.design == "did" else np.zeros(table.n, dtype=int)
    ok = np.isfinite(x) & np.isfinite(y) & (unit >= 0)
    mine = ok & (table[t.group].values == 1) if t.design == "did" else ok
    if mine.sum() < 30 or np.abs(y[mine] - np.round(y[mine])).max() > 1e-6 * max(
            1.0, np.abs(y[mine]).max()):
        return None
    when, step, who = _steps(x[mine], y[mine], unit[mine])
    if step is None:
        return None
    kinds: dict[tuple, int] = {}
    for u in np.unique(who):
        d = step[who == u]
        if np.count_nonzero(d) >= COPIED and kinds.setdefault(
                (when[who == u].tobytes(), d.tobytes()), u) != u:
            step[who == u], who[who == u] = 0.0, -1
    dates, at = np.unique(when[who >= 0], return_inverse=True)
    if dates.size < 29:
        return None
    own = np.bincount(at, step[who >= 0])
    s, rest = own, ok & (table[t.group].values == 0) if t.design == "did" else None
    if rest is not None and np.unique(unit[rest]).size >= OTHERS:
        then, d, _ = _steps(x[rest], y[rest], unit[rest])
        if d is not None:
            d = pd.DataFrame({"d": d, "way": np.sign(d)}).groupby(then)
            most = (d["way"].median().abs() == 1) & (d.size() >= OTHERS)  # went the same way
            usual = d["d"].median().where(most).reindex(dates).fillna(0.0)
            s = own - np.bincount(at) * usual.to_numpy()
    inside = (x[mine] >= t.cutoff - 1e-9) & ~(x[mine] >= t.end - 1e-9)
    none = any(np.median(y[mine][side]) == 0 for side in (inside, ~inside) if side.any())
    return _Moves(dates, own, s, none)


def _steps(x: np.ndarray, y: np.ndarray, unit: np.ndarray
           ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """(period, step, unit) for every period of a unit but its first one. A period that a unit has
    twice counts once, with the average; no steps if that is no whole number."""
    d = pd.DataFrame({"u": unit, "x": x, "y": y}).groupby(["u", "x"], sort=True)["y"].mean()
    y = d.to_numpy()
    if np.abs(y - np.round(y)).max(initial=0.0) > 1e-6 * max(1.0, np.abs(y).max(initial=0.0)):
        return x[:0], None, unit[:0]
    y, u = np.round(y), d.index.get_level_values(0).to_numpy()
    same = u[1:] == u[:-1]
    return d.index.get_level_values(1).to_numpy()[1:][same], np.diff(y)[same], u[1:][same]


def _changes(s: np.ndarray, w: int) -> np.ndarray:
    """How far the usual number of the ``w`` periods from a step on lies from that of the ``w``
    periods before it, for every step."""
    y = pd.Series(np.concatenate([[0.0], np.cumsum(s)]))
    before = y.rolling(w, min_periods=1).median().to_numpy()
    after = y[::-1].rolling(w, min_periods=1).median().to_numpy()[::-1]
    return after[1:] - before[:-1]


def _averages(s: np.ndarray, w: int) -> np.ndarray:
    """The same with averages, for many series at once (one per row)."""
    n = s.shape[1]
    total = np.zeros((s.shape[0], n + 2))
    np.cumsum(np.cumsum(s, axis=1), axis=1, out=total[:, 2:])  # of the numbers, which begin at 0
    i = np.arange(1, n + 1)
    low, high = np.maximum(i - w, 0), np.minimum(i + w, n + 1)
    return (total[:, high] - total[:, i]) / (high - i) - (total[:, i] - total[:, low]) / (i - low)


def _look(s: np.ndarray, at: np.ndarray, way: float, places: np.ndarray, rng: np.random.Generator,
          widths: tuple[int, ...]) -> _Place | None:
    """Compares the change at one of the steps ``at`` with that at all steps that lie apart from
    every one of the ``places``. None if there are hardly any.

    As many periods apart as are compared, and no more: one step moves the usual number only of
    those dates that are half as far away. Thirty helpers who were there for two weeks would be a
    change at the day, a fortnight later, on which one person comes, and a larger one before."""
    n, best, piles, closer = s.size, None, {}, 0.0
    off, steady = np.abs(np.arange(n)[:, None] - places).min(axis=1), s.mean()
    for w in widths:
        whole = slice(w - 1, n - w + 1)  # where there are so many periods on both sides
        apart = off[whole] >= w
        if apart.sum() < APART * w:
            break
        size = _changes(s, w)
        beside = np.abs(size[whole]) * apart
        here, other = float((way * size[at]).max()), float(beside.max())
        if other == 0:  # nothing else lasts: then what came and went on one day has to do
            other = float((np.abs(s[whole]) * apart).max())
        p = _Place(here > FEW and other > 0 and here >= FAR * other, False, w <= WIDTHS[0],
                   max(here, 0.0), other, _runs(beside >= max(here, 0.5)))
        if p.far:
            step = float((way * s[at]).max())
            return replace(p, here=step) if p.at_once and step > 0.6 * here else p
        # if twice as many periods see far more than that, it happened elsewhere
        if best is None or _clear(p) > _clear(best) and p.here <= 2.5 * closer:
            best = p
        closer = p.here
        inside = at[(at >= w // 2) & (at < n - w // 2)]
        if w > WIDTHS[0] and inside.size:
            mean = _averages(s[None] - steady, w)[0]
            pile = float(np.minimum(way * size, way * mean)[inside].max())
            if pile > FEW and pile >= TWICE * other:
                piles[w] = pile
    if best is None or not piles:
        return best
    i = int(at[at.size // 2])
    near = s[max(0, i - NEARBY): i + NEARBY]
    return replace(best, piled=_in_no_other_order(near - near.mean(), piles, rng))


def _clear(p: _Place) -> tuple[float, float]:
    """How much a change stands out, by its share of the next largest one and by its size."""
    return round(p.here / max(p.other, 0.5), 1), p.here


def _runs(yes: np.ndarray) -> int:
    """How many stretches of neighbours are there?"""
    return int(yes[0]) + int((yes[1:] & ~yes[:-1]).sum())


def _in_no_other_order(s: np.ndarray, piles: dict[int, float], rng: np.random.Generator) -> bool:
    """Do the moves add up to less in nearly every other order? ``piles`` are the sums by width. The
    largest single step is there in every order. Where 999 orders leave it open, more are tried:
    the same table gets the same answer."""
    level = 0.01 / (len(WIDTHS) - 1)
    as_much, tried = dict.fromkeys(piles, 1), 1
    rows = max(1, min(999, int(2e6 // s.size)))
    while tried < 10_000:
        mixed = rng.permuted(np.tile(s, (rows, 1)), axis=1)
        tried += rows
        for w, size in piles.items():
            sums = np.abs(_averages(mixed, w)[:, w // 2: s.size - w // 2])
            as_much[w] += int((sums.max(axis=1) >= size - 1e-9).sum())
        if tried >= 1000:
            p = min(as_much.values()) / tried
            if p <= level / 2 or p > 3 * level:
                break
    return min(as_much.values()) / tried <= level
