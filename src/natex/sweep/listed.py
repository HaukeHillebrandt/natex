"""Who is listed: an outcome that nobody can change.

Every maker has its home country, and every report shows its models the same number of examples. If
the share of Chinese models rises then, no maker has moved: others are listed from that date on. And
twenty rows out of one report are one observation, not twenty.

So the outcome is looked at inside every column of names, links or reports that the rows share. If
it never varies within one of them, there are two cases. Where a name comes back at several dates,
the step says who is listed, and nothing else. Where every name has one date, a real change looks
the same, but it has to be clear when every name counts once.

In a panel nobody need be the same all the time to do this. Units that come and go are followed one
by one there, each against its usual level. Few of a new chip are in use when it comes out, far
fewer than usual later on: the makers that it joins lose something on that day, it seems, although
nothing has gone. So a change is measured once more with those units that are there on both sides.
"""

from __future__ import annotations

import numpy as np

from natex.sweep.columns import ColumnTable
from natex.sweep.designs import SPELL, Job, Test, part_of, run_job
from natex.sweep.findings import LISTED, Check, Finding, _by_design, _told, _told_bend
from natex.sweep.spell_events import place

NAMES = 6  # different ones that are seen again: fewer are kinds of rows, and no sources
SHARED = 2 / 3  # of the rows have a name that is seen again
SAME = 0.95  # of these rows hold the usual value of their name
SPREAD = 0.1  # of the variance is left within the names: what is rare is the usual nowhere


def who_is_listed(table: ColumnTable, t: Test, rng: np.random.Generator) -> Check | None:
    """Does the outcome of a break in time belong to the names in another column?"""
    if table[t.running].kind != "time" or t.design not in ("its", "did") or t.kind == "spell" or (
            table.panel is not None or table.series is not None or t.target not in table):
        return None
    v, x = table[t.target], table[t.running].values
    known = np.isfinite(x) & np.isfinite(v.values)
    if t.group is not None:
        known &= np.isfinite(table[t.group].values)
    late, comes_back, once = x >= t.cutoff, None, None
    ids = {**table.units, **{k: _ids(a) for k, a in table.small.items()}}
    for name, unit in ids.items():
        rows = np.flatnonzero(known & (unit >= 0))
        if name == v.source or rows.size == 0:
            continue
        u = np.unique(unit[rows], return_inverse=True)[1].ravel()
        if not _belongs_to(u, v.values[rows], int(known.sum())):
            continue
        size, after = np.bincount(u), np.bincount(u, late[rows])
        first, last = (_ends(u, x[rows], how) for how in (np.minimum, np.maximum))
        if size[last > first].sum() < 0.5 * size[size > 1].sum():
            if once is None or size.size < once[1].size:
                once = name, rows[np.unique(u, return_index=True)[1]]
        elif _side_by_side(first[size > 1], last[size > 1]) and (
                comes_back is None or size.size > comes_back[1]):
            comes_back = name, size.size, int(((after > 0) & (after < size)).sum())
    if comes_back is not None:
        name, _, both = comes_back
        return Check(LISTED, False, f"it is the same in all rows of each {name}, " + (
            f"and no {name} has rows before and after: the {name} explains the step" if both == 0
            else f"also for the {both} that have rows before and after: what changes is who is "
            "listed" if both > 1 else "so what changes is who is listed"))
    return None if once is None else _counted_once(table, t, *once, rng)


def who_is_there(table: ColumnTable, f: Finding, rng: np.random.Generator) -> None:
    """Is the change of ``f`` in a panel left with the units that have rows on both sides of it?
    If it is, but of quite another size, the sentence tells that one too. Nothing is said where
    nobody comes or goes."""
    t = f.test
    if table.panel is None or not table.periods(t.running) or t.design not in ("its", "did") or (
            t.target not in table):
        return
    name, part, spell = table.panel.unit, part_of(table, t), t.kind == SPELL
    r, v, unit = part[t.running], part[t.target], table.units[name]
    if v.source in (name, *table.cells):
        return
    x, flag = r.values, np.zeros(unit.size) if t.group is None else part[t.group].values
    known = (unit >= 0) & np.isfinite(x) & np.isfinite(v.values) & np.isfinite(flag)
    late = (x >= t.cutoff) & ~(spell & (x >= t.end))
    before, after = (np.bincount(unit[known & side], minlength=unit.max() + 1) > 0
                     for side in (~late, late))
    gone = known & (before != after)[unit]
    if not gone.any():
        return
    some = f"each {name} that has rows {'then and at other times' if spell else 'before and after'}"
    count = f"({np.unique(unit[known & ~gone]).size} of {np.unique(unit[known]).size})"
    if any(not (known & ~gone & (flag == side)).any() for side in np.unique(flag[known])):
        return f.add(Check(LISTED, False, f"nothing is left to compare with only {some} {count}"))
    few = Check(LISTED, None, f"too few rows of {some} {count}")
    try:
        stay = part_of(table.blank(t.target, gone), t)
        left = _by_design(stay, t, rng, False, ()).effect
    except (ValueError, np.linalg.LinAlgError):
        return f.add(few)
    share = left.estimate / f.effect.estimate
    if not np.isfinite(share):
        return f.add(few)
    job = Job(t.design, t.running, (t.target,), t.group, t.unit, label=t.label, **place(t))
    if 0.5 <= share <= 2:
        return f.add(Check(LISTED, True, f"remains with only {some} {count}"))
    clear = share > 0 and next(a.p_value for a in run_job(stay, job, rng, replicas=199)
                               if a.kind == t.kind) <= 0.01
    if clear:
        told = _told_bend(v, r, left) if t.kind == "kink" else _told(v, left)
        f.sentence += f" With only {some} it is {told.right} instead of {told.left}."
        return f.add(Check(LISTED, True, f"still clear with only {some} {count}, but of another "
                           "size"))
    # a part of the rows gives another answer than all of them, and the less sure it is the more so
    luck = 2 * np.sqrt(max(left.se**2 - f.effect.se**2, 0.0))
    if abs(f.effect.estimate - left.estimate) < luck:
        return f.add(Check(LISTED, None, f"not clear with only {some} {count}, but that may be "
                           "chance: they are few"))
    return f.add(Check(LISTED, False, f"mostly gone with only {some} {count}: what changes is who "
                       "is listed"))


def _ids(names: np.ndarray) -> np.ndarray:
    known = np.array([q is not None for q in names])
    out = np.full(names.size, -1)
    out[known] = np.unique(names[known].astype(str), return_inverse=True)[1]
    return out


def _belongs_to(u: np.ndarray, y: np.ndarray, rows: int) -> bool:
    """Is ``y`` the same in all rows of one name? An error here or there is no change."""
    size = np.bincount(u)
    again = size[u] > 1
    names = int((size > 1).sum())
    if names < NAMES or again.sum() < SHARED * rows or y.min() == y.max():
        return False
    cells, n = np.unique(np.c_[u[again], y[again]], axis=0, return_counts=True)
    usual = np.zeros(size.size)
    np.maximum.at(usual, cells[:, 0].astype(int), n)
    if usual.sum() < SAME * again.sum():
        return False
    mean = np.bincount(u, y) / size
    within = ((y - mean[u])[again] ** 2).sum() / (again.sum() - names)
    return bool(within <= SPREAD * y.var())


def _ends(u: np.ndarray, x: np.ndarray, how: np.ufunc) -> np.ndarray:
    out = np.full(u.max() + 1, np.inf if how is np.minimum else -np.inf)
    how.at(out, u, x)
    return out


def _side_by_side(first: np.ndarray, last: np.ndarray) -> bool:
    """Are the names there at the same time? Else they are periods: what differs between the first
    and the second phase of a law is no matter of who is listed."""
    order = np.argsort(first, kind="stable")
    return bool(np.mean(first[order][1:] < np.maximum.accumulate(last[order])[:-1]) > 0.5)


def _counted_once(table: ColumnTable, t: Test, name: str, rows: np.ndarray,
                  rng: np.random.Generator) -> Check:
    """The same search with one row for every name."""
    keys = [t.running, t.target] + ([] if t.group is None else [t.group])
    small = ColumnTable(rows.size, [table[k].take(rows) for k in keys], {}, [],
                        rows_are=table.rows_are)
    where = {} if t.label is None else dict(label=t.label, **place(t))
    again = [a.p_value for a in run_job(small, Job(t.design, t.running, (t.target,), t.group,
                                                   **where), rng, replicas=199) if a.kind == t.kind]
    clear = bool(again) and again[0] <= 0.01
    return Check(LISTED, clear, f"clear as well when every {name} counts once ({rows.size} of them)"
                 if clear else f"it is the same in all rows of each {name}, and when every {name} "
                 f"counts once, no change is clear among the {rows.size} of them")
