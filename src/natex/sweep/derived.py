"""Columns that only repeat another one: logs, squares, lags, changes, products, calendar marks.

Tables prepared for a regression carry the same information several times over.
Every copy asks every question once more, and a break in one copy comes back as a
"finding" along another: the square of the year jumps where the war dummy does.
So copies are recognised by their values, to within rounding, and set aside with
the reason. The first column stays, or the one whose name is part of the other's
(``wage`` rather than ``lwage``).

What is computed from two columns can say something of its own. A yes/no column
that is the product of two others (``treated × after``) declares a
difference-in-differences; it is kept and reported in ``Copies.products``.

A column that is a piecewise linear function of another one is a policy schedule:
a benefit with a cap, a tax above an allowance. :func:`schedule` says where it bends.
"""

from __future__ import annotations

import re
from collections.abc import Collection
from dataclasses import dataclass, field

import numpy as np

LAGS = (1, 2, 3, 4, 12)
FEW = 20  # rows needed to call two columns the same


@dataclass
class Copies:
    reasons: dict[str, str] = field(default_factory=dict)  # variable -> what it repeats
    base: dict[str, str] = field(default_factory=dict)  # variable -> the one it was computed from
    original: dict[str, str] = field(default_factory=dict)  # copy on another scale -> original
    opposites: dict[str, str] = field(default_factory=dict)  # yes/no column -> its opposite
    once: dict[str, str] = field(default_factory=dict)  # 1 in the first of the periods that
    # another yes/no column marks -> that one
    products: dict[str, tuple[str, str]] = field(default_factory=dict)  # product -> factors


def raw(v) -> np.ndarray:
    """Values in the units of the file."""
    if v.transform != "log10":
        return v.values
    y = 10.0**v.values
    return y if v.none is None else np.where(np.isclose(y, v.none, rtol=1e-9, atol=0), 0.0, y)


def _step(x: np.ndarray) -> float:
    """The rounding step of a column: 1 for whole numbers, 0.01 for two decimals, ..."""
    size = float(np.abs(x).max())
    if size == 0:
        return 0.0
    top = int(np.floor(np.log10(size)))
    for digits in range(top, top - 9, -1):
        step = 10.0**digits
        if all(np.abs(v / step - np.round(v / step)).max() < 1e-6 * max(1.0, size / step)
               for v in (x[:60], x)):  # the first rows mostly settle it
            return step
    return 1e-7 * size  # stored in single precision, or not rounded at all


def _shapes(x: np.ndarray):
    """(words, function) for everything people compute from one column."""
    yield "a rescaled copy of", lambda v: v
    if x.min() > 0:
        yield "the logarithm of", np.log
    elif x.min() == 0 and (x > 0).any():
        yield "the logarithm (0 where there is none) of", lambda v: np.where(
            v > 0, np.log(np.where(v > 0, v, 1.0)), 0.0)
    if x.min() >= 0:
        yield "the square root of", np.sqrt
        yield "the logarithm of one plus", np.log1p
    yield "the inverse hyperbolic sine of", np.arcsinh
    yield "the square of", np.square
    yield "the cube of", lambda v: v**3
    if not (x == 0).any() and (x.min() > 0) == (x.max() > 0):
        yield "the reciprocal of", lambda v: 1.0 / v
    if x.max() < 50 and x.min() > -50:
        yield "the exponential of", np.exp


def _computed(y: np.ndarray, fx: np.ndarray, blur: np.ndarray, step: float) -> bool:
    """Is y = a + b fx, but for the rounding of y (``step``) and of fx (``blur``)?"""
    centred = fx - fx.mean()
    scale = float(centred @ centred)
    if not np.isfinite(scale) or scale <= 0:
        return False
    b = float(centred @ (y - y.mean())) / scale
    allowed = 1.1 * (step + np.abs(b) * blur)
    if not allowed.mean() < 0.02 * y.std():
        return False
    return bool((np.abs(y - y.mean() - b * centred) <= allowed).all())


def _one_way(y: np.ndarray, x: np.ndarray) -> bool:
    """Whether y rises, or falls, along x or along its size, as all shapes do: of every two rows
    that clearly differ in y, eight in ten agree on it."""
    higher = y[:, None] - y > 0.2 * y.std()
    most = 0.8 * np.count_nonzero(higher)
    return any(max(np.count_nonzero(higher & (v[:, None] > v)),
                   np.count_nonzero(higher & (v[:, None] < v))) >= most for v in (x, np.abs(x)))


def function_of(y: np.ndarray, x: np.ndarray) -> str | None:
    """What y is as a function of x alone, in words, or None."""
    ok = np.isfinite(x) & np.isfinite(y)
    n = int(ok.sum())
    if n < FEW or n < 0.95 * np.isfinite(y).sum():
        return None
    x, y = x[ok], y[ok]
    few = np.unique(np.linspace(0, n - 1, 60).astype(int))  # most pairs already fail on these
    if not _one_way(y[few], x[few]):
        return None
    sx, sy = _step(x), _step(y)
    for words, f in _shapes(x):
        def blur(v, f=f):
            return np.nan_to_num(np.abs(f(v + sx / 2) - f(v)))

        with np.errstate(all="ignore"):
            for b in (np.zeros_like, blur):  # computed from these values, or before rounding them
                if all(
                    _computed(y[part], f(x[part]), b(x[part]), sy) for part in (few, slice(None))
                ):
                    levels = np.unique(x).size
                    return words if levels >= 5 and np.unique(y).size >= 0.5 * levels else None
    return None


def straight_lines(
    x: np.ndarray, y: np.ndarray, *, exact: bool, most: int = 4, short: int = 5,
) -> tuple[np.ndarray, list[tuple[int, int, float, float]], float] | None:
    """The straight lines that y is made of along x, with at most ``most`` bends and steps.

    Returns the values of x, each line as (first value, end, level at zero, slope), and how far
    rounding may have moved y. None when y is no such function of x. Every line must hold at
    ``short`` values or more. Amounts may be off as far as rounding explains, also when x was
    rounded after y had been computed from it. Not when ``exact``: with one reading per date,
    a few lines describe every smooth series, population say, within a rounding step.
    """
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < FEW:
        return None
    # most columns already fail on 300 rows: they turn round more often than lines and steps can
    spread, few = float(np.ptp(y)), np.linspace(0, x.size - 1, min(x.size, 300)).astype(int)
    move = np.diff(y[few[np.argsort(x[few])]])
    move = move[np.abs(move) > 0.04 * spread]  # by more than rounding explains
    if np.count_nonzero(np.sign(move[1:]) != np.sign(move[:-1])) > 2 * most:
        return None
    order = np.argsort(x, kind="stable")
    ux, first = np.unique(x[order], return_index=True)
    low, high = (f.reduceat(y[order], first) for f in (np.minimum, np.maximum))
    round_x, round_y = _step(x), _step(y)
    uy, m = (low + high) / 2, ux.size
    if m < 3 * short or np.abs(high - low).max() > 0.01 * spread:
        return None
    # next to one huge value all others look rounded to the same number, as if they were on a line
    usual = float(np.diff(np.quantile(np.unique(y), [0.25, 0.75]))[0])
    if exact or round_y > min(0.01 * spread, 0.25 * usual):  # years since a reform: exact or not
        round_x = round_y = 0.0

    def line(i: int, j: int) -> tuple[float, float, float] | None:
        """(level at zero, slope, tolerance) when points i to j - 1 lie on one line."""
        u, v = ux[i:j], uy[i:j]
        d = u - u.mean()
        b = float(d @ v / (d @ d)) if j - i > 1 else 0.0
        a = float(v.mean() - b * u.mean())
        blur = abs(b) * round_x  # whole years are exact, amounts in cents were rounded
        allowed = (
            1.1 * (round_y + (blur if blur < 0.005 * spread else 0.0)) + 1e-9 * np.abs(v).max()
        )
        fits = max(np.abs(v - a - b * u).max(), ((high - low)[i:j] / 2).max()) <= allowed
        return (a, b, allowed) if fits else None

    lines, i = [], 0
    while i < m:
        good, bad = min(i + 2, m), m + 1  # the longest line from here, by bisection
        if line(i, m) is not None:
            good, bad = m, m + 1
        while bad - good > 1:
            j = (good + bad) // 2
            good, bad = (j, bad) if line(i, j) is not None else (good, j)
        lines.append((i, good, line(i, good)))
        i = good
        if len(lines) > most + 1:
            return None
    # a point or two between two lines belong to the corner
    lines = [p for p in lines if p[1] - p[0] >= short]
    if sum(j - i for i, j, _ in lines) < 0.95 * m:
        return None
    parts = lines[:1]
    for start, end, (a, b, wide) in lines[1:]:
        begin, stop, (a1, b1, wide1) = parts[-1]
        ends = ux[[begin, stop - 1, start, end - 1]]
        if np.abs(a - a1 + (b - b1) * ends).max() <= wide + wide1:  # a slip in one row broke it
            parts[-1] = begin, end, (a, b, wide) if end - start > stop - begin else (a1, b1, wide1)
        else:
            parts.append((start, end, (a, b, wide)))
    return ux, [(i, j, a, b) for i, j, (a, b, _) in parts], max(p[2][2] for p in parts)


def schedule(x: np.ndarray, y: np.ndarray, *, exact: bool = False, bends: bool = False
             ) -> list[float] | None:
    """Where y, if it is made of a few straight lines along x, changes its slope or its level.

    None when y is no such function of x, or a single line (then it is only a copy). With
    ``bends`` also when it changes its level somewhere.
    """
    found = straight_lines(x, y, exact=exact)
    if found is None or len(found[1]) < 2 or \
            np.unique(y[np.isfinite(x) & np.isfinite(y)]).size < 5:
        return None
    ux, lines, wide = found
    out = []
    for (_, end, a1, b1), (start, _, a2, b2) in zip(lines, lines[1:]):
        corner = (a1 - a2) / (b2 - b1) if b1 != b2 else np.nan
        slack = wide / abs(b2 - b1) if b1 != b2 else 0.0  # the first cents are rounded away
        near = ux[max(end - 2, 0)] - slack <= corner <= ux[min(start + 1, ux.size - 1)] + slack
        if bends and not near:
            return None
        out.append(float(corner if near else ux[start]))
    return out


def corner_slack(x: np.ndarray, y: np.ndarray, at: float, *, exact: bool = False) -> float:
    """How far rounding may have moved the corner of an amount nearest to ``at``: two lines cross
    there, and the less they differ in slope the less sure is where."""
    found = straight_lines(x, y, exact=exact)
    if found is None:
        return 0.0
    _, lines, wide = found
    off = [(abs((a1 - a2) / (b2 - b1) - at), wide / abs(b2 - b1))
           for (_, _, a1, b1), (_, _, a2, b2) in zip(lines, lines[1:]) if b1 != b2]
    far, slack = min(off, default=(0.0, 0.0))
    return slack if far <= slack else 0.0  # two level lines do not cross there: it is a step


def amount_of(x: np.ndarray, y: np.ndarray) -> bool:
    """Is x how much the yes/no column y is worth: a pension next to "retired", the size of a loan
    next to "approved"?

    All who go without have 0. Nearly all of the others have more or less, and not all of them the
    same. An outcome that is often 0 is no such amount, what only the old in the North get is not
    how much the North is worth, and neither is the number of a region."""
    ok = np.isfinite(x) & np.isfinite(y)
    for side in (0, 1):
        none, some = np.unique(x[ok & (y == side)]), x[ok & (y == 1 - side)]
        if (
            none.size == 1
            and none[0] == 0
            and np.unique(some).size > 1
            and np.mean(some != 0) > 0.9
        ):
            return True
    return False


def _equal(a: np.ndarray, b: np.ndarray, blur, least: int, scaled: bool = False) -> bool:
    """The same values wherever both are known, but for rounding, and values that vary.

    ``scaled`` allows another unit: a is then a linear function of b."""
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < least or np.unique(a[ok]).size < 5:
        return False
    a, b, blur = a[ok], b[ok], np.broadcast_to(blur, a.shape)[ok]
    if scaled:
        return _computed(a, b, blur, 1e-6 * float(np.abs(a).max()))
    for wide in (0.0, 1.1):  # computed from these values, or before rounding them
        allowed = wide * blur + 1e-6 * (np.abs(b) + np.abs(a).max())
        if (np.abs(a - b) <= allowed).all() and allowed.mean() < 0.02 * a.std():
            return True
    return False


def _in_order(y: np.ndarray, x: np.ndarray, group: np.ndarray) -> str | None:
    """Is y an earlier value of x, or its change since the period before? (rows in time order)"""
    known = int(np.isfinite(y).sum())
    least = max(10, known // 2)
    sy, sx = (_step(v[np.isfinite(v)]) if np.isfinite(v).any() else 0.0 for v in (y, x))
    for k in LAGS:
        if x.size <= k + 10:
            break
        same = group[k:] == group[:-k]
        now, before = np.where(same, x[k:], np.nan), np.where(same, x[:-k], np.nan)
        moving = np.isfinite(now) & np.isfinite(before)
        if not moving.any() or (now[moving] != before[moving]).mean() < 0.3:
            continue  # a column that rarely changes equals its own past
        if _equal(y[k:], before, sy, least) or _equal(y[k:], before, 0.0, least, scaled=True):
            return f"{{}}, {k} period{'s' if k > 1 else ''} earlier"
        if k == 1:
            with np.errstate(all="ignore"):
                change = now - before
                if _equal(y[1:], change, sy + 2 * sx, least):
                    return "the change in {}"
                for part in (change / before, np.log(now / before)):
                    for unit in (1.0, 100.0):
                        blur = sy + unit * 2 * sx / np.abs(before)
                        if _equal(y[1:], unit * part, blur, least):
                            return "the relative change in {}"
    return None


_ADDED_UP = re.compile(r"\b(?:cum|cumul|cumulated|cumulative|cumulatively|running total|to date"
                       r"|so far)\b")


def _adds_up(name: str, total: np.ndarray, part: np.ndarray, group: np.ndarray) -> bool:
    """Is ``total`` the sum of ``part`` up to every row, given that part is its change?

    It begins with the first part. A stock that is known together with its change does not, unless
    the table begins in the middle and only the name can tell. (rows in time order)"""
    if _ADDED_UP.search(re.sub(r"[^a-z]+", " ", name.lower())):
        return True
    first = np.r_[True, group[1:] != group[:-1]] & np.isfinite(total) & np.isfinite(part)
    known = np.isfinite(total[np.r_[True, group[1:] != group[:-1]]]).sum()
    return bool(first.sum() >= max(1, 0.5 * known) and np.mean(
        np.abs(total[first] - part[first]) <= 1e-6 * (1 + np.abs(total[first]))) >= 0.8)


def _base_first(a, b) -> bool:
    """Is ``a`` the original of the two? The name that is part of the other, else the first."""
    x, y = a.source.lower(), b.source.lower()
    return not (y in x and x != y)


def _fitted(variables) -> dict[str, str]:
    """``allfitted`` next to ``all``: values computed from a model of that column."""
    names = {v.source.lower().replace(" ", "").replace("_", ""): v.source for v in variables}
    out = {}
    for v in variables:
        name = v.source.lower().replace(" ", "").replace("_", "")
        for word in ("fitted", "predicted", "residuals", "residual", "resid", "yhat"):
            rest = name.removeprefix(word) if name.startswith(word) else name.removesuffix(word)
            if rest != name and rest in names:
                out[v.key] = f"values fitted to {names[rest]}"
    return out


def _products(numbers, flags, left) -> dict[str, str]:
    """Numeric columns among ``left`` that are a yes/no column, or a sign, times another one."""
    out = {}
    place = {v.key: i for i, v in enumerate(numbers)}
    for c in left:
        y = raw(c)
        ok = np.isfinite(y)
        for z in numbers:  # the same margin, seen from the other side
            x = raw(z)
            both = ok & np.isfinite(x)
            if z is c or z.key in out or both.sum() < max(FEW, 0.95 * ok.sum()) or not np.allclose(
                    np.abs(y[both]), np.abs(x[both]), rtol=1e-6, atol=0):
                continue
            if _base_first(c, z) if place[c.key] < place[z.key] else not _base_first(z, c):
                continue  # then the other one is the copy
            turned = both & (x != 0) & (np.sign(x) != np.sign(y))
            if turned.any() and np.unique(np.abs(x[turned])).size >= 5:
                out[c.key] = f"{z.key}, with the opposite sign in some rows"
                break
        if c.key in out:
            continue
        on = ok & (y != 0)
        if not (0.02 < on.sum() / max(ok.sum(), 1) < 0.98):
            continue
        for z in numbers:
            if z is c or z.key in out:
                continue
            x = raw(z)
            if not np.isfinite(x[on]).all() or np.unique(x[on]).size < 3 or not np.allclose(
                    y[on], x[on], rtol=1e-6, atol=0):
                continue
            b = next((b for b in flags if (b.values[on] == 1).all()
                      and (b.values[ok & ~on & (x != 0)] == 0).all()), None)
            if b is not None or np.unique(x[on]).size >= 8:
                out[c.key] = f"{b.key} × {z.key}" if b is not None else (
                    f"{z.key} in some rows, 0 in the others")
                break
    return out


def _calendar_marks(flags, times) -> list[str]:
    """Yes/no columns that only name a month, a year or another single period."""
    marks, ends = [], []
    for b in flags:
        for t in times:
            ok = np.isfinite(b.values) & np.isfinite(t.values)
            when, at = np.unique(t.values[ok], return_inverse=True)
            if when.size < 4:
                continue
            share = np.bincount(at, b.values[ok]) / np.bincount(at)
            if ((share > 0) & (share < 1)).any():
                continue
            starts = np.flatnonzero(np.diff(np.r_[0, share, 0]) > 0)
            stops = np.flatnonzero(np.diff(np.r_[0, share, 0]) < 0)
            length = stops - starts
            gaps = np.diff(starts)
            if starts.size >= 3 and gaps.min() == gaps.max() and (
                    length[1:-1] == length[1]).all() and length.max() <= gaps[0] / 2:
                marks.append(b.key)
                break
            if starts.size == 1 and length[0] == 1:
                (ends if starts[0] in (0, when.size - 1) else marks).append(b.key)
                break
    # a mark for the first or the last period alone could be a policy, one of many is none
    return marks + (ends if len(marks) >= 2 else [])


def _unit_marks(flags, ids: np.ndarray) -> dict[str, np.ndarray]:
    """Yes/no columns that are 1 for a single panel unit: column -> its rows."""
    out = {}
    size = np.bincount(ids[ids >= 0])
    for b in flags:
        on = b.values == 1
        mine = np.unique(ids[on])
        if mine.size == 1 and mine[0] >= 0 and on.sum() == size[mine[0]]:
            out[b.key] = on
    return out


def _first_periods(flags, order: np.ndarray, group: np.ndarray) -> dict[str, str]:
    """``grant`` is 1 in the year of a grant, and ``cgrant`` says whether there has been one so far.
    Neither repeats the other: the grant may matter in its year only. The name of the first is the
    shorter one; else it is a mark for the change of the other. A few rows may be missing."""
    out, same = {}, np.r_[False, group[1:] == group[:-1]]
    here = {v.key: v.values[order] for v in flags}
    for b in flags:
        change = np.where(same, here[b.key] - np.r_[np.nan, here[b.key][:-1]], np.nan)
        begins = change == 1
        if begins.sum() < 3 or np.nanmin(change) < 0:
            continue
        for c in flags:
            z = here[c.key]
            known = np.isfinite(z) & np.isfinite(change)
            if c is not b and _base_first(c, b) and not (z[known] > begins[known]).any() and (
                    np.mean(z[begins] == 1) >= 0.8):
                out[c.key] = b.key
    return out


def _switch_marks(flags, numbers, order: np.ndarray, group: np.ndarray, own: Collection[str]
                  ) -> dict[str, str]:
    """Yes/no columns that repeat another one with a delay, or only mark where it changes: 1 in
    the period in which a policy starts, and -1 where it ends. Those in ``own`` repeat nothing."""
    out = {}
    signs = [v for v in numbers if v.kind == "numeric" and v.transform == "identity"
             and set(np.unique(v.values[np.isfinite(v.values)])) == {-1.0, 0.0, 1.0}]

    def before(x: np.ndarray) -> np.ndarray:
        return np.r_[np.nan, np.where(group[1:] == group[:-1], x[:-1], np.nan)]

    here = {v.key: v.values[order] for v in (*flags, *signs)}
    for c in (*flags, *signs):
        for b in flags:
            if b is c or {b.key, c.key} & set(out) or c.key in own:
                continue
            x = here[b.key]
            change = x - before(x)
            for words, y in (("the change in {}", change), ("{}, 1 period {}", before(x)),
                             ("the change in {}, 1 period {}", before(change))):
                delay = words.startswith("{}")
                z = here[c.key]
                ok = np.isfinite(y) & np.isfinite(z)
                if (y[ok] == 1).sum() < 3 or (y[ok] != z[ok]).any() or (
                        2 * ok.sum() < np.isfinite(z).sum()):
                    continue
                if delay and (x[ok] != y[ok]).sum() < 3:
                    continue  # one that rarely changes equals its own past
                if delay and not _base_first(b, c):
                    out[b.key] = words.format(c.key, "later")
                else:
                    out[c.key] = words.format(b.key, "earlier")
                break
    return out


def _opposites(flags) -> dict[str, str]:
    seen: dict[bytes, str] = {}
    out = {}
    for b in flags:
        turned = np.nan_to_num(1.0 - b.values, nan=-9.0).tobytes()
        if turned in seen:
            out[b.key] = seen[turned]
        else:
            seen[np.nan_to_num(b.values, nan=-9.0).tobytes()] = b.key
    return out


def _crossed(flags, support: int) -> dict[str, tuple[str, str]]:
    """Yes/no columns that are the product of two others which cross: treated × after."""
    if len(flags) < 3:
        return {}
    on = np.stack([(b.values == 1).astype(float) for b in flags])
    both = on @ on.T
    size = np.diag(both)
    known = np.stack([np.isfinite(b.values) for b in flags])
    out = {}
    for c, b in enumerate(flags):
        inside = np.flatnonzero((both[c] == size[c]) & (size > size[c]))
        for i, p in enumerate(inside):
            q = next((q for q in inside[i + 1:] if both[p, q] == size[c]), None)
            if q is None:
                continue
            ok = known[c] & known[p] & known[q]
            cells = [(on[p][ok] == u) & (on[q][ok] == v) for u in (0, 1) for v in (0, 1)]
            if min(int(m.sum()) for m in cells) >= support and (
                    on[c][ok] == on[p][ok] * on[q][ok]).all():
                out[b.key] = (flags[p].key, flags[q].key)
                break
    return out


def find_copies(
    variables: list, *, order: np.ndarray | None = None, group: np.ndarray | None = None,
    unit: str = "unit", names: np.ndarray | None = None, keep: Collection[str] = (),
    support: int = 10,
) -> Copies:
    """Which variables repeat others.

    ``order`` sorts the rows by unit and time and ``group`` is the unit of every row, for
    lags and changes; None when rows have no order. ``unit`` and ``names`` say what the units
    are called. ``keep`` are never set aside.
    """
    out = Copies()
    numbers = [v for v in variables if v.kind in ("numeric", "time")]
    flags = [v for v in variables if v.kind == "binary" and v.transform == "flag"]
    times = [v for v in numbers if v.kind == "time"]

    def drop(v, why: str) -> None:
        if v.key not in keep and v.kind != "time":
            out.reasons.setdefault(v.key, why)

    def came_from(x: str, y: str) -> bool:
        """Is x computed, directly or not, from y?"""
        while x in out.base:
            x = out.base[x]
            if x == y:
                return True
        return False

    fitted = _fitted([v for v in variables if v.transform != "reported"])
    for v in numbers:
        if v.key in fitted:
            drop(v, fitted[v.key])
    columns = {v.key: raw(v) for v in numbers}
    sorted_ = {} if order is None else {k: x[order] for k, x in columns.items()}
    who = None if order is None else (np.zeros(order.size) if group is None else group[order])
    for i, a in enumerate(numbers):
        for b in numbers[i + 1:]:
            one, two = (a, b) if _base_first(a, b) else (b, a)
            for x, y in ((one, two), (two, one)):
                if y.key in out.reasons or y.kind == "time" or came_from(x.key, y.key):
                    continue
                words = function_of(columns[y.key], columns[x.key])
                if words == "the exponential of" and x.kind != "time" and not (
                        {x.key, y.key} & {*out.reasons, *keep}) and (
                        back := function_of(columns[x.key], columns[y.key])) is not None:
                    x, y, words = y, x, back  # the number itself stays, wherever its log stands
                if words is not None:  # both stay when the copy was asked for
                    out.original[y.key] = out.base[y.key] = x.key
                    drop(y, f"{words} {x.key}")
                    break
                words = None if order is None else _in_order(sorted_[y.key], sorted_[x.key], who)
                if words == "the change in {}" and x.kind != "time" and x.key not in keep and (
                        _adds_up(x.source, sorted_[x.key], sorted_[y.key], who)):
                    out.base[x.key] = y.key
                    drop(x, f"the running total of {y.key}")
                    break
                if words is not None:
                    out.base[y.key] = x.key
                    drop(y, words.format(x.key))
                    break
    left = [v for v in numbers if v.key not in out.reasons]
    for key, words in _products(numbers, flags, left).items():
        drop(next(v for v in numbers if v.key == key), words)
    for key in _calendar_marks(flags, times):
        drop(next(v for v in flags if v.key == key), "a mark for the calendar")
    if group is not None:
        for key, on in _unit_marks(flags, group).items():
            level = "" if names is None else f" = {names[on][0]}"
            drop(next(v for v in flags if v.key == key), f"a mark for {unit}{level}")
        out.once = _first_periods(flags, order, who)
        for key, words in _switch_marks(flags, numbers, order, who, out.once).items():
            drop(next(v for v in variables if v.key == key), words)
    flags = [v for v in flags if v.key not in out.reasons]
    out.opposites = {k: o for k, o in _opposites(flags).items() if k not in keep}
    out.products = _crossed([v for v in flags if v.key not in out.opposites], support)
    return out
