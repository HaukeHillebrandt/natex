"""What the rows next to a date or a cutoff say, in numbers that stand in the table.

A level "just before" is the end of a line through many rows. Beside it belongs what everybody can
count: of how many rows a share is a share, whether something begins there, and how far apart the
rows are between which the change lies.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from natex.data.parse import tells_age
from natex.sweep.breaks import LAST
from natex.sweep.columns import ColumnTable, Variable
from natex.sweep.designs import Test, count_of, part_of
from natex.sweep.findings import (
    Finding,
    _ends,
    _left_out,
    _level,
    _plain,
    _told,
    _where,
    logs_of,
    name_of,
    than,
    who,
)
from natex.sweep.nearest import LONGEST, steps_of
from natex.words import apart, capitalized

SPANS = ((1 / 12, "month"), (0.25, "3 months"), (1.0, "12 months"))  # along a calendar
ENOUGH = 10  # rows on each side of a date that a count needs
NEAREST_ROWS = 20  # where there is no calendar
FAR = 4.0  # times the usual distance between two rows: nobody knows what happened in between
MONTHS = 45 / 365  # and no shorter than that: the name of one month says enough then
OFF = 0.25  # of a jump: if the nearest rows lie further from the lines than that, it is told
TOLD = ("its", "rd", "within", "did")  # designs with rows before and after, or below and above


def _rows(table: ColumnTable, t: Test) -> tuple[np.ndarray, np.ndarray]:
    """Place and outcome of the rows that changed: all, or those of the group."""
    part = part_of(table, t)
    x, y = part[t.running].values, part[t.target].values
    ok = np.isfinite(x) & np.isfinite(y)
    if t.group is not None:
        ok &= table[t.group].values == 1
    return x[ok], y[ok]


def _calendar(r: Variable) -> bool:
    return r.kind == "time" and r.transform == "date" and not tells_age(r.key)


def _with(v: Variable, rows: str, yes: bool = True) -> str:
    """"rows that report price", "rows without kind = a"."""
    if v.transform == "reported":
        return f"{rows} that {'' if yes else 'do not '}report {v.source}"
    return f"{rows} {'with' if yes else 'without'} {v.key}"


def in_between(table: ColumnTable, f: Finding) -> None:
    """Where no row lies for long, or where everything hangs on the rows of one day, nobody knows
    the date: then both ends are named between which the change lies."""
    t, r, rows = f.test, table[f.test.running], table.rows_are
    if t.kind != "jump" or t.design not in ("its", "did") or t.label is not None or (
            "climb" in f.evidence or r.kind != "time" or tells_age(r.key)):
        return
    x, _ = _rows(table, t)
    before, after = x[x < t.cutoff], x[x >= t.cutoff]
    if min(before.size, after.size) < LAST:
        return
    first, last, usual = before.max(), after.min(), np.median(np.diff(np.unique(x)))
    whose = "" if t.group is None else f" for {who(table[t.group])}"
    if last - first > max(FAR * usual, MONTHS if r.transform == "date" else 0.0):
        why = (f"No {rows.removesuffix('s')}{whose} lies between {r.place(first)} and "
               f"{r.place(last)}: the change may have come at any time in between.")
    else:
        moved = _without_a_day(table, f)
        if moved is None:
            return
        first, last, days = moved
        day = " to ".join(dict.fromkeys(map(r.place, days)))
        why = (f"The date hangs on the {rows} of {day}: without them the change lies between "
               f"{r.place(first)} and {r.place(last)}.")
        first, last = min(first, *days), max(last, *days)
    if (x_ := r.show(first)) == (y_ := r.show(last)):
        return
    f.evidence["between"] = (float(first), float(last))
    f.headline = f.headline.replace(_where(r, t), f"between {x_} and {y_}", 1)
    f.sentence += f" {why}"


def _without_a_day(table: ColumnTable, f: Finding) -> tuple | None:
    """(last place before, first place after, (first, last place left out)), if the change lies
    elsewhere as soon as the day right after it, or right before it, is left out. Many days are
    compared as averages of a few. Not in a series: there every value is a day of its own."""
    s, c = steps_of(table, f, f.test), f.test.cutoff
    if s is None or s.weight.max() <= 1:
        return None
    j, u = int(np.searchsorted(s.start, c - 1e-9)), s.center - c
    # how much worse the line of the time before describes each value than that of the time after
    off = [s.y - level - slope * u for level, slope in s.lines]
    worse = s.weight * (off[0] ** 2 - off[1] ** 2)
    for out, same in ((j, j), (j - 1, j - 1)):
        keep = np.arange(s.y.size) != out
        q = replace(s, **{k: getattr(s, k)[keep] for k in ("start", "end", "center", "y", "weight")})
        near = range(max(1, same - LONGEST), min(q.y.size, same + LONGEST + 1))
        fits = {b: float(worse[keep][:b].sum()) for b in near}
        b, (lo, hi) = min(fits, key=fits.get), f.test.cutoff_ci
        # a place inside the interval of the date is no news: the noise may move it that far
        if b > same and out == j and q.end[b - 1] >= hi - 1e-9 or (
                b < same and out == j - 1 and q.start[b] <= lo + 1e-9):
            return float(q.end[b - 1]), float(q.start[b]), (float(s.start[out]), float(s.end[out]))
    return None


def _one_sided(t: Test, x: np.ndarray, yes: np.ndarray, left: np.ndarray, right: np.ndarray
               ) -> tuple[np.ndarray, np.ndarray, list[bool]]:
    """Rows before and after, and on which side all are the same. The first rows that differ may
    lie a few rows before the day that was found: then that is where it begins."""
    places = np.unique(x)
    j = int(np.searchsorted(places, x[right].min()))
    lo = min(t.cutoff_ci[0], places[max(j - ENOUGH, 0)])
    hi = max(t.cutoff_ci[1], places[min(j + ENOUGH, places.size) - 1])
    odd = x[left & (yes != yes[x.argmin()])], x[right & (yes != yes[x.argmax()])]
    if not odd[0].size or odd[0].min() >= lo:
        start = odd[0].min() if odd[0].size else np.inf
        left, right = left & (x < start), right | (left & (x >= start))
    elif not odd[1].size or odd[1].max() <= hi:
        start = odd[1].max() if odd[1].size else -np.inf
        left, right = left | (right & (x <= start)), right & (x > start)
    return left, right, [side.sum() > LAST and np.unique(yes[side]).size == 1
                         for side in (left, right)]


def in_counts(table: ColumnTable, f: Finding) -> None:
    """Of how many rows is a share a share? 0% of 27 rows and 77% of 374 is an answer that
    everybody can judge. And where one side has none of them, or all, something begins or ends
    there: that is told, and no jump."""
    t = f.test
    if t.kind != "jump" or t.design not in TOLD or table[t.target].kind != "binary":
        return
    v, r = table[t.target], table[t.running]
    x, y = _rows(table, t)
    yes, rows = y == 1, table.rows_are
    left, right = x < f.evidence.get("climb", (t.cutoff,))[0], x >= t.cutoff
    if min(left.sum(), right.sum()) <= LAST:
        return
    left, right, exact = _one_sided(t, x, yes, left, right)
    timed = r.kind == "time" and not tells_age(r.key)
    switch = t.clear and any(exact) and timed and "climb" not in f.evidence
    only = not yes[left if exact[0] else right][0]  # on one side only: with it, or without it
    yes = yes == (only if switch else True)
    c = x[right].min()
    sides = list(zip((left, right), exact, ("before", "after") if timed else ("below", "above")))
    span = next(((width, name) for width, name in SPANS if _calendar(r) and all(
        (np.abs(x[side] - c) < width).sum() >= ENOUGH for side, all_, _ in sides
        if not all_)), None)
    told = []
    for side, all_, way in sides:
        away, mine = np.abs(x[side] - c), yes[side]
        if not all_ and span is not None:
            mine, way = mine[away < span[0]], f"in the {span[1]} {way}"
        elif not all_ and mine.size > NEAREST_ROWS:
            mine, way = mine[np.argsort(away, kind="stable")[:NEAREST_ROWS]], f"just {way}"
        told.append((f"{mine.sum():,} of {mine.size:,}", way))
    (a, before), (b, after) = told
    counts, whose = f"{a} {rows} {before} and {b} {after}", "" if t.group is None else (
        f" for {who(table[t.group])}")
    if not switch:
        f.sentence += f" In the table that is{whose} {counts}."
        return
    here = x[(right if exact[0] else left) & yes]
    what, which = _with(v, rows, only), "first" if exact[0] else "last"
    if "between" in f.evidence:
        x_, y_ = map(r.show, f.evidence["between"])
        named = f"the {which} {what}{whose} come between {x_} and {y_}"
    else:
        day = r.place(float(here.min() if exact[0] else here.max()))
        named = f"the {which} {what}{whose} are from {day}"
    size = _told(f.evidence["values"], f.effect)
    f.headline, rest = capitalized(named), f.sentence.partition(f"{size.both}.")[2]
    f.sentence = f"{capitalized(named)}: {counts}."
    if size.size:
        against = f"Compared with all other {rows}" if t.design == "did" else (
            f"By lines through the {rows} on both sides")
        f.sentence += f" {against}, the {name_of(v, rows)} is {size.size} afterwards" + (
            "" if size.rough else f" (95% interval {size.interval})") + "."
    f.sentence += rest


def in_the_table(table: ColumnTable, f: Finding) -> None:
    """The ends of two lines can lie far from the nearest values. For a series, and wherever they
    do, the averages of these stand beside them. Where the interval leaves open whether anything
    changes, the two levels say more than is known, and only the averages remain."""
    t, e = f.test, f.effect
    if t.kind != "jump" or t.design not in ("its", "rd", "within") or "climb" in f.evidence:
        return
    v, r = table[t.target], table[t.running]
    timed = r.kind == "time" and not tells_age(r.key)
    first, second = ("before", "after") if timed else ("below", "above")
    told, unclear = _told(f.evidence["values"], e), e.ci[0] <= 0 <= e.ci[1]
    if unclear and told.size:
        f.sentence = f.sentence.replace(
            f"goes from {told.left} just {first} to {told.right} just {second}"
            f"{'' if timed else ' that point'}{told.both}",
            f"is {told.size} just {second} {than(told.size)} just {first} (95% interval "
            f"{told.interval})", 1)
    if v.kind == "binary":
        return  # its rows were counted
    x, y = _rows(table, t)
    series = table.serial(t.running) and np.unique(x).size == x.size
    means, few = [], LAST if series else NEAREST_ROWS
    for side in (x < t.cutoff, x >= t.cutoff):
        near = np.argsort(np.abs(x[side] - t.cutoff), kind="stable")[:few]
        if near.size < few:
            return
        means.append(float(y[side][near].mean()))
    off = max(abs(means[0] - e.left), abs(means[1] - e.right))
    if not (series or unclear or off > OFF * abs(e.estimate)):
        return
    a, b = (_level(v, q) for q in means) if _ends(v) is not None else apart(
        *(_plain(v, q) for q in means))
    kind = "average" if logs_of(v) is None else "typical value"
    what = "values" if series else f"{table.rows_are} just"
    f.sentence += (f" In the table the {kind} of the {few} {what} {first} is {a} and of the {few} "
                   f"{'' if series else 'just '}{second} {b}"
                   f"{', with the season in them' if f.evidence['values'].season else ''}.")


def why_left_out(table: ColumnTable, f: Finding, reasons: dict[str, list]) -> list:
    """Sorts the stretches of time that were left out by the reason that their values show, and
    returns them. Those that lie inside each other are one."""
    t, e, x = f.test, f.effect, table[f.test.running].values
    stretches: list[tuple[float, float]] = []
    for a, b in sorted(t.outside):
        if stretches and a <= stretches[-1][1]:
            a, b = stretches[-1][0], max(b, stretches.pop()[1])
        stretches.append((a, b))
    for q in stretches:
        why = "what was different then ended again"
        if t.cutoff < q[0] < t.end:  # in the middle of a change that lasted for a while
            there, level, usual = (x >= q[0] - 1e-9) & (x < q[1] - 1e-9), e.right, e.left
            if t.group is not None:
                there &= table[t.group].values == 1
            if t.target in table:
                y = table[t.target].values[there]
                mean = y[np.isfinite(y)].mean() if np.isfinite(y).any() else np.nan
            else:
                wide = np.diff(f.evidence["edges"][:2])[0] if "edges" in f.evidence else np.nan
                mean = there.sum() * wide / (q[1] - q[0])
                level, usual = count_of(level), count_of(usual)
            way = np.sign(level - usual)
            why = ("the level was as usual then" if not way * (mean - (level + usual) / 2) > 0 else
                   "the level changed once more then" if not way * (mean - level) > 0 else
                   f"the level was even {'higher' if way > 0 else 'lower'} then")
        reasons.setdefault(why, []).append(q)
    return stretches


def at_once(f: Finding, q: tuple[float, float], when: str) -> None:
    """If the values right after a date are left out, "just after" is years later."""
    t = f.test
    if t.kind == "jump" and q[0] <= t.gap[1] + 1e-9 and q[1] > t.cutoff:
        f.sentence = f.sentence.replace(" just after", " afterwards", 1)
        f.assumption = f.assumption.replace("at that moment", when, 1)


def not_complete(x: np.ndarray, edges: np.ndarray, of: int, rows: str, step: str | None) -> str:
    """Rows before the first and after the last whole period. Those that were left out for another
    reason are told with that reason."""
    early, late = int((x < edges[0]).sum()), int((x > edges[-1]).sum())
    which = " and the ".join(name for name, n in (("first", early), ("last", late)) if n)
    return _left_out(early + late, of, rows, "they lie at the far ends" if step is None else
                     f"the {which} {step} may not be complete")
