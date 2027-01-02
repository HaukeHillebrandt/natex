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
    Check,
    Finding,
    _ends,
    _left_out,
    _level,
    _plain,
    _told,
    _where,
    called,
    logs_of,
    name_of,
    than,
    who,
)
from natex.sweep.local import MIN_SIDE
from natex.sweep.nearest import LONGEST, steps_of
from natex.words import apart, capitalized

ENOUGH = 10  # rows on each side of a date that a count needs
FEWEST = 5  # rows that a change has to be carried by: a launch of three is no change of a habit
SPANS = (  # along a calendar, and how many rows they need on each side
    (1 / 12, "month", ENOUGH), (0.25, "3 months", ENOUGH), (1.0, "12 months", ENOUGH // 2))
RARE = 20  # rows without exception for each one in which a beginning may lie beside its date
NEAREST_ROWS = 20  # where there is no calendar
FAR = 4.0  # times the usual distance between two rows: nobody knows what happened in between
MONTHS = 45 / 365  # and no shorter than that: the name of one month says enough then
OFF = 0.25  # of a jump: if the nearest rows lie further from the lines than that, it is told
TOLD = ("its", "rd", "within", "did")  # designs with rows before and after, or below and above


def _rows(table: ColumnTable, t: Test, units: bool = False) -> tuple[np.ndarray, ...]:
    """Place and outcome of the rows that changed: all, or those of the group. With ``units`` also
    whose they are, if the table follows several units; else all are of one. Those of one launch
    may count for less in the test, but here they are what everybody finds in the table."""
    part = part_of(table, t, events=False)
    x, y = part[t.running].values, part[t.target].values
    ok = np.isfinite(x) & np.isfinite(y)
    if t.group is not None:
        ok &= table[t.group].values == 1
    if units:
        whose = np.zeros(x.size, int) if table.panel is None else table.units[table.panel.unit]
        return x[ok], y[ok], whose[ok]
    return x[ok], y[ok]


def _timed(r: Variable) -> bool:
    return r.kind == "time" and not tells_age(r.key)


def _sides(table: ColumnTable, f: Finding) -> tuple:
    """Place and outcome of the rows that changed, which of them lie before and after, and on which
    side all are the same. What begins does so with its first row, and that may lie a few rows
    beside the day that was found: so few that it is rarely by chance that no other lies before."""
    t, climb = f.test, f.evidence.get("climb")
    x, y = _rows(table, t)
    left, right = x < (climb or (t.cutoff,))[0], x >= t.cutoff
    if table[t.target].kind != "binary" or min(left.sum(), right.sum()) <= LAST:
        return x, y, left, right, [False, False]
    if climb is None and t.clear and _timed(table[t.running]):
        new, old = x[y != y[x.argmin()]], x[y != y[x.argmax()]]
        new, old = new.min() if new.size else np.inf, old.max() if old.size else -np.inf
        if (right & (x < new)).sum() <= ENOUGH and (
                (x < new).sum() >= max(ENOUGH, RARE * (left & (x >= new)).sum())):
            left, right = x < new, x >= new
        elif (left & (x > old)).sum() <= ENOUGH and (
                (x > old).sum() >= max(ENOUGH, RARE * (right & (x <= old)).sum())):
            left, right = x <= old, x > old
    return x, y, left, right, [side.sum() >= ENOUGH and np.unique(y[side]).size == 1
                               for side in (left, right)]


def _calendar(r: Variable) -> bool:
    return _timed(r) and r.transform == "date"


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
            "climb" in f.evidence or not _timed(r)):
        return
    x, y, left, right, exact = _sides(table, f)
    if min(left.sum(), right.sum()) < LAST:
        return
    first, last, usual = x[left].max(), x[right].min(), np.median(np.diff(np.unique(x)))
    whose = "" if t.group is None else f" for {who(table[t.group])}"
    short = MONTHS if r.transform == "date" else 0.0
    far = last - first > max(FAR * usual, short)
    if far and t.outside and ((z := _rows(table, replace(t, outside=()))[0]) > first).any() and (
            z[z > first].min() < last):
        return  # there are rows, but something else happened then: see ``again._since``
    if far:
        why = (f"There are no {rows}{whose} between {r.place(first)} and {r.place(last)}: the "
               f"change may have come at any time in between.")
    else:
        moved = _next_to_it(x, y, left, right, exact, max(2 * FAR * usual, short)) or (
            _without_a_day(table, f))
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


def _next_to_it(x: np.ndarray, y: np.ndarray, left: np.ndarray, right: np.ndarray, exact: list,
                far: float) -> tuple | None:
    """(last place before, first place after, the day twice), if without the rows of the first day
    after the change, or of the last day before it, its date would be ``far`` away."""
    day = x[right].min()
    there = right & (x > day) & ((y != y[left][0]) if exact[0] else True)
    if there.any() and (new := x[there].min()) - day > far:
        return float(x[(x < new) & (x != day)].max()), float(new), (day, day)
    day = x[left].max()
    there = left & (x < day) & ((y != y[right][0]) if exact[1] and not exact[0] else True)
    if there.any() and day - (old := x[there].max()) > far:
        return float(old), float(x[(x > old) & (x != day)].min()), (day, day)
    return None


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
        q = replace(s, **{k: getattr(s, k)[keep]
                          for k in ("start", "end", "center", "y", "weight")})
        near = range(max(1, same - LONGEST), min(q.y.size, same + LONGEST + 1))
        fits = {b: float(worse[keep][:b].sum()) for b in near}
        b, (lo, hi) = min(fits, key=fits.get), f.test.cutoff_ci
        # a place inside the interval of the date is no news: the noise may move it that far
        if b > same and out == j and q.end[b - 1] >= hi - 1e-9 or (
                b < same and out == j - 1 and q.start[b] <= lo + 1e-9):
            return float(q.end[b - 1]), float(q.start[b]), (float(s.start[out]), float(s.end[out]))
    return None


def _nearest(away: np.ndarray, few: int) -> np.ndarray:
    """The ``few`` rows that lie nearest, and all others that are as near as the last of them: 25
    pupils have the last score below, and nobody can say which of them are the nearest 20."""
    return away <= np.partition(away, few - 1)[few - 1]


def _say(f: Finding, words: str) -> None:
    """Adds what the rows say, before what is told of the others."""
    own, others, rest = f.sentence.partition(" Among the others ")
    f.sentence = f"{own} {words}{others}{rest}"


def in_counts(table: ColumnTable, f: Finding) -> None:
    """Of how many rows is a share a share? 0% of 27 rows and 77% of 374 is an answer that
    everybody can judge. And where one side has none of them, or all, something begins or ends
    there: that is told, and no jump."""
    t = f.test
    if t.kind != "jump" or t.design not in TOLD or table[t.target].kind != "binary":
        return
    v, r = table[t.target], table[t.running]
    x, y, left, right, exact = _sides(table, f)
    yes, rows = y == 1, table.rows_are
    if min(left.sum(), right.sum()) <= LAST:
        return
    timed = _timed(r)
    switch = t.clear and any(exact) and timed and "climb" not in f.evidence
    only = not yes[left if exact[0] else right][0]  # on one side only: with it, or without it
    yes = yes == (only if switch else True)
    c = x[right].min()
    sides = list(zip((left, right), exact, ("before", "after") if timed else ("below", "above")))
    span = next(((width, name) for width, name, few in SPANS if _calendar(r) and all(
        (np.abs(x[side] - c) < width).sum() >= few for side, all_, _ in sides
        if not all_)), None)
    told = []
    for side, all_, way in sides:
        away, mine = np.abs(x[side] - c), yes[side]
        if not all_ and span is not None:
            mine, way = mine[away < span[0]], f"in the {span[1]} {way}"
        elif not all_ and mine.size > NEAREST_ROWS:
            mine, way = mine[_nearest(away, NEAREST_ROWS)], f"just {way}"
        told.append((f"{mine.sum():,} of {mine.size:,}", way))
    (a, before), (b, after) = told
    counts, whose = f"{a} {rows} {before} and {b} {after}", "" if t.group is None else (
        f" for {who(table[t.group])}")
    if not switch:
        _say(f, f"In the table that is{whose} {counts}.")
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
        others = t.design == "did" and not f.evidence.get("alone")
        against = f"Compared with all other {rows}" if others else (
            f"By lines through the {rows} on both sides")
        f.sentence += f" {against}, the {name_of(v, rows)} is {size.size} afterwards" + (
            "" if size.rough else f" (95% interval {size.interval})") + "."
    f.sentence += rest
    if exact[0] and only and t.label is None and v.key != v.source and not (
            v.values[r.values < here.min()] == 1).any():
        f.add(Check("there before", False, f"no row of the table has {v.key} before that: "
                    "something new came out, or was entered for the first time. That is no effect "
                    "on what was there", decisive=True))


def in_few_rows(table: ColumnTable, f: Finding) -> None:
    """How many rows carry a change that ended again, if they are few. Of one launch or two, all is
    known but whether the next one would have been like that as well. And three rows in a row that
    have what one in twenty has come up somewhere in a long list, by luck alone."""
    t, count = f.test, f.evidence.get("carried")  # as many as they count for
    if count is None or count >= 3 * MIN_SIDE:
        return
    part, group = part_of(table, t, events=False), None if t.group is None else table[t.group]
    x, y = part[t.running].values, part[t.target].values
    here = (x >= t.cutoff) & (x < t.end) & (True if group is None else group.values == 1)
    there, known = int(here.sum()), int((here & np.isfinite(y)).sum())

    def mine(n: int, more: str = "") -> str:
        whose = " and".join(filter(None, (f" {called(group)}" if group else "", more)))
        rows = table.rows_are.removesuffix("s") if n == 1 else table.rows_are
        return f"{n} {rows}{' with' if whose else ''}{whose}"

    _say(f, f"There {'is' if there == 1 else 'are'} {mine(there)} at that time" + (
        "." if known == there else f", and {part[t.target].source} is known for {known} of them."))
    if count < MIN_SIDE:
        what = mine(known, "" if known == there else f" a known {part[t.target].source}")
        f.add(Check("enough rows", False if count < FEWEST else None, f"only {what} at that time"
                    if known == count else f"the {what} at that time count as {count}",
                    decisive=count < FEWEST, needed=True))


def or_smooth(f: Finding) -> None:
    """A jump that a steep curve describes almost as well is told with that, not only in the list
    of checks: "just before" and "just after" promise more than is known."""
    t = f.test
    if t.kind == "jump" and "climb" not in f.evidence and any(
            c.name == "sharp" and c.passed is False for c in f.checks):
        _say(f, "A steep but smooth curve describes this almost as well" + (
            ", so it may have taken a while." if t.design in ("its", "did") else "."))


def in_the_table(table: ColumnTable, f: Finding) -> None:
    """The ends of two lines can lie far from the nearest values. For a series, and wherever they
    do, the averages of these stand beside them. Where the interval leaves open whether anything
    changes, the two levels say more than is known, and only the averages remain."""
    t, e = f.test, f.effect
    if t.kind != "jump" or t.design not in ("its", "rd", "within") or "climb" in f.evidence:
        return
    v, r = table[t.target], table[t.running]
    timed = _timed(r)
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
    means, n, few = [], [], LAST if series else NEAREST_ROWS
    for side in (x < t.cutoff, x >= t.cutoff):
        if side.sum() < few:
            return
        near = _nearest(np.abs(x[side] - t.cutoff), few)
        means.append(float(y[side][near].mean()))
        n.append(int(near.sum()))
    off = max(abs(means[0] - e.left), abs(means[1] - e.right))
    if not (series or unclear or off > OFF * abs(e.estimate)):
        return
    a, b = (_level(v, q) for q in means) if _ends(v) is not None else apart(
        *(_plain(v, q) for q in means))
    kind = "average" if logs_of(v) is None else "typical value"
    what = "values" if series else f"{table.rows_are} just"
    _say(f, f"In the table the {kind} of the {n[0]:,} {what} {first} is {a} and of the {n[1]:,} "
            f"{'' if series else 'just '}{second} {b}"
            f"{', with the season in them' if f.evidence['values'].season else ''}.")


def why_left_out(table: ColumnTable, f: Finding, reasons: dict[str, list], known: bool = False
                 ) -> list:
    """Sorts the stretches of time that were left out by the reason that their values show, and
    returns them. Those that lie inside each other are one. ``known``: they were named in advance,
    and nobody looked at their values."""
    t, e, x = f.test, f.effect, table[f.test.running].values
    stretches: list[tuple[float, float]] = []
    for a, b in sorted(t.outside):
        if stretches and a <= stretches[-1][1]:
            a, b = stretches[-1][0], max(b, stretches.pop()[1])
        stretches.append((a, b))
    for q in stretches:
        why = "that time may have been different too" if known else (
            "what was different then ended again")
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
