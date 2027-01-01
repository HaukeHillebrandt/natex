"""Is a jump where the finding says it is? The values of the table right beside it tell.

The size of a jump is what two lines leave open between them, and the lines run over years. A climb
over four quarters leaves a gap between two lines as well, with a level "just before" that the
series had never reached. So the nearest values before have to lie nearer to the level before, and
the nearest ones after nearer to the level after. Where they do not, in this order:

a climb        the values go from one level to the other in several steps in one direction. That is
               told with its first and its last day, and is never strong
another date   inside the interval of the date, where the values do lie at the two levels
fewer values   lines through a shorter stretch end where the nearest values are
none of these  the finding is weak

One or two values that scatter prove nothing. As many count as it takes to tell the two levels
apart: one where the noise is small, a hundred rows where it is twice as large as the jump.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from natex.data.parse import tells_age
from natex.sweep.breaks import LAST, MAX_BINS, bin_series
from natex.sweep.columns import ColumnTable
from natex.sweep.designs import Test, borders, count_of, part_of, periods_of
from natex.sweep.findings import (
    NEAREST,
    Check,
    Finding,
    _average,
    _ends,
    _level,
    _plain,
    _told,
    _where,
    called,
    step_name,
    than,
)
from natex.sweep.local import _ar
from natex.words import apart, capitalized

APART = 4.0  # standard errors that the two levels have to be apart for an average to tell them
LONGEST = 10  # steps of a climb
FEWEST = 3  # steps in one direction that make a climb: one value in between is half a period
LARGEST = 0.6  # of a climb in one of its steps: with more in it that step is the jump
CLEARLY = 8.0  # how much better (in twice the logarithm of the likelihood) a climb has to be
CLOSE = 2.0  # of climbs that describe the values about as well as the best one, the longest counts
RUN = 5  # rows that come close together are a run: one job, one delivery
TINY = 10.0  # times closer than rows are on average
SHORTER = (0.7, 0.5, 0.35, 0.25)  # of the window
MANY = 1000  # values that count on their own, if each has one row or rows do not hang together
ASKED = ("its", "rd", "within", "did", "arrivals", "density")  # of which there are averages in order


@dataclass(frozen=True)
class Steps:
    """The averages between which a jump lies, in order, and what the finding says of them."""

    start: np.ndarray  # first place of each: a day, a month, a score
    end: np.ndarray
    center: np.ndarray
    y: np.ndarray  # for one group against the others, the gap between them
    weight: np.ndarray  # rows behind each
    lines: tuple[tuple[float, float], tuple[float, float]]  # (level at the jump, slope) per side
    width: float  # how far these lines reach
    drift: bool = False  # one slope on both sides: a gap that drifts
    rho: float = 0.0  # what one value shares with the next


def steps_of(table: ColumnTable, f: Finding, t: Test) -> Steps | None:
    """The averages behind a finding, on the scale on which its jump was measured."""
    seen, whole, rho = f.evidence, float("inf"), t.rho if t.rho > 0 else 0.0
    if "series" in seen:
        s, (level, slope) = seen["series"], seen["gap_line"]
        lines = (level, slope), (level + f.effect.estimate, slope)
        return Steps(s.start, s.end, s.center, s.difference, s.weights, lines, whole, True,
                     rho)
    if "lines" not in seen:
        return None
    lines = seen["lines"]["left"], seen["lines"]["right"]
    if "edges" in seen:
        edges = seen["edges"]
        use = periods_of(edges, t)
        first, last, z = edges[:-1][use], edges[1:][use], seen["counts"][use]
        return Steps(first, last, (first + last) / 2, z, np.ones(z.size), lines,
                     f.effect.bandwidth, rho=rho)
    if seen.get("alone"):  # a group without others to compare with is a table of its own
        table, t = table.within(t.group), replace(t, design="its", group=None)
    part = part_of(table, t)
    part = part.within(t.group) if t.design == "within" else part
    x, y = part[t.running].values, seen["values"].values
    ok = np.isfinite(x) & np.isfinite(y)
    alone = not table.serial(t.running) or np.unique(x[ok]).size == ok.sum()
    b = bin_series(x[ok], MANY if alone else MAX_BINS, borders(t, t.cutoff))
    return Steps(b.start, b.end, b.center, b.mean(y[ok]), b.count, lines, f.effect.bandwidth,
                 rho=rho)


def straight(s: Steps, c: float, b: int, width: float) -> tuple | None:
    """Lines through the values before number ``b`` and from it on, no further than ``width`` from
    ``c``: ((level at c, slope) twice, what they leave over)."""
    u = s.center - c
    use = np.abs(u) < width
    after = np.arange(u.size)[use] >= b
    if min(after.sum(), (~after).sum()) < LAST + 1:
        return None
    u, r = u[use], np.sqrt(s.weight[use])
    X = np.stack([~after, after, *([u] if s.drift else [u * ~after, u * after])], axis=1)
    fit = np.linalg.lstsq(X * r[:, None], s.y[use] * r, rcond=None)[0]
    rest = s.y[use] - X @ fit
    return ((fit[0], fit[2]), (fit[1], fit[-1])), float(r**2 @ rest**2)


def at_the_levels(s: Steps, c: float, lines: tuple, width: float) -> bool | None:
    """Do the nearest values on each side lie nearer to the level of their own side? None: they
    scatter so much that no few of them can tell. What one value shares with the next one does not
    make them scatter."""
    b = int(np.searchsorted(s.start, c - 1e-9))
    size, u = lines[1][0] - lines[0][0], s.center - c
    said = []
    for line, mine, way in ((lines[0], np.arange(b - 1, -1, -1), 1.0),
                            (lines[1], np.arange(b, u.size), -1.0)):
        mine = mine[np.abs(u[mine]) < width] if np.isfinite(width) else mine
        off = way * np.sign(size) * (s.y[mine] - line[0] - line[1] * u[mine])  # towards the other
        w = s.weight[mine]
        if mine.size < LAST + 1:
            said.append(None)
            continue
        noise = (1 - s.rho**2) * float(w @ off**2) / max(mine.size - 2, 1)
        rows, mean = np.cumsum(w), np.cumsum(w * off) / np.cumsum(w)
        enough = int(np.argmax(APART**2 * noise <= size**2 * rows)) + 1 if (
            APART**2 * noise <= size**2 * rows[-1]) else mine.size
        if 2 * enough > mine.size:
            said.append(None)
        else:
            said.append(not (mean[:enough] > abs(size) / 2).all())
    return False if False in said else None if None in said else True


def climb(s: Steps, c: float, there: bool | None) -> tuple[int, int] | None:
    """The last value at the old level and the first one at the new level, if the way between them
    takes several steps. ``there``: do the nearest values lie at the two levels?

    A date in the middle of a climb has the lower half of it before and the upper half after, so
    its nearest values may well lie at the two levels. Then the climb has to describe the values
    much better than any jump does. Where they do not, as well is enough, if every step goes the
    same way."""
    j = int(np.searchsorted(s.start, c - 1e-9))
    near = np.flatnonzero(np.abs(s.center - c) < s.width)
    if near.size < 2 * LAST + 2:
        return None
    u, r = (s.center - c)[near], np.sqrt(s.weight[near] / s.weight[near].mean())[:, None]
    y, tried = _ar(s.y[near, None] * r, s.rho), []
    for a in range(max(near[0] + LAST, j - LONGEST), j):
        for b in range(j, min(near[-1] - LAST, a + LONGEST) + 1):
            if 1 < b - a < FEWEST:
                continue
            first, last = s.center[[a, b]] - c
            X = np.stack([np.ones(u.size), u, np.clip((u - first) / (last - first), 0, 1),
                          *([] if s.drift else [np.clip(u - last, 0, None)])], axis=1)
            X = _ar(X * r, s.rho)
            rest = float(((y - X @ np.linalg.lstsq(X, y, rcond=None)[0]) ** 2).sum())
            tried.append((near.size * np.log(max(rest, 1e-300)), a, b))
    jump = min((way[0] for way in tried if way[2] - way[1] == 1), default=-np.inf)
    ways = sorted(way for way in tried if way[2] - way[1] > 1 and way[0] < jump)
    clear = bool(ways) and jump - ways[0][0] > CLEARLY
    if not ways or not (clear or there is False):
        return None
    up, fits = np.sign(s.lines[1][0] - s.lines[0][0]), []
    for rest, a, b in ways:
        step = up * np.diff(s.y[a : b + 1])
        if step.sum() > 0 and step.max() <= LARGEST * step.sum() and rest < ways[0][0] + CLOSE:
            fits.append(((step > 0).all(), b - a if (step > 0).all() else -rest, a, b))
    one_way, _, a, b = max(fits, default=(False, 0, 0, 0))
    return (a, b) if fits and (clear or one_way) else None


def another_date(s: Steps, c: float, first: float, last: float) -> float | None:
    """The place from ``first`` to ``last`` at which the two sides lie at two levels; that which
    leaves least to the noise, if there are several."""
    size, best = s.lines[1][0] - s.lines[0][0], (np.inf, None)
    for b in np.flatnonzero((s.start > first) & (s.start <= last + 1e-9)):
        at = float(s.start[b])
        fit = None if at == c else straight(s, at, int(b), s.width)
        if fit is None or not (fit[0][1][0] - fit[0][0][0]) / size > 0.5:
            continue
        if at_the_levels(s, at, fit[0], s.width) is True:
            best = min(best, (fit[1], at))
    return best[1]


def shorter(s: Steps, c: float) -> float | None:
    """The widest shorter window in which the lines end where the nearest values are."""
    b, size = int(np.searchsorted(s.start, c - 1e-9)), s.lines[1][0] - s.lines[0][0]
    for part in SHORTER if np.isfinite(s.width) else ():
        fit = straight(s, c, b, part * s.width)
        if fit is not None and (fit[0][1][0] - fit[0][0][0]) * size > 0 and at_the_levels(
                s, c, fit[0], part * s.width) is True:
            return part * s.width
    return None


def edge_of_a_run(x: np.ndarray, y: np.ndarray, c: float, before: float, after: float
                  ) -> tuple[float, float] | None:
    """(last place before, first place after) at the end of the run of rows that the cut at ``c``
    goes through: the results of one job, minutes apart, among jobs that are days apart. None if
    the cut is between two runs, or if the rows come one by one."""
    places = np.unique(x)
    j, gaps = int(np.searchsorted(places, c - 1e-12)), np.diff(places)
    if not 0 < j < places.size or gaps.size < 2 * RUN:
        return None
    usual = (places[-1] - places[0]) / gaps.size
    wide = np.flatnonzero(gaps > usual / TINY)  # between these the rows come close together
    first = int(wide[wide < j - 1].max(initial=-1)) + 1
    last = int(wide[wide > j - 1].min(initial=gaps.size))
    if gaps[j - 1] > usual / TINY or last - first + 1 < RUN:
        return None
    inside = y[(x >= places[first]) & (x <= places[last])].mean()
    new = first if abs(inside - after) < abs(inside - before) else last + 1
    if not 0 < new < places.size or gaps[new - 1] < usual:
        return None
    return float(places[new - 1]), float(places[new])


# ---------------------------------------------------------------------------------------
# what the finding says then
# ---------------------------------------------------------------------------------------


def settled(table: ColumnTable, f: Finding, again: Callable[..., Finding]) -> Finding:
    """The finding told where its jump is, and a check that says whether it is there.
    ``again(test, window)`` measures it at another place, or with lines of another length."""
    t, r = f.test, table[f.test.running]
    timed = r.kind == "time" and not tells_age(r.key)
    s = steps_of(table, f, t) if t.design in ASKED and np.isfinite(f.effect.estimate) else None
    if s is None:
        return f
    if timed and t.label is None and t.design in ("its", "did"):
        part = part_of(table, t)
        x, y = part[t.running].values, part[t.target].values
        ok = np.isfinite(x) & np.isfinite(y)
        ok &= True if t.group is None else table[t.group].values == 1
        edge = edge_of_a_run(x[ok], y[ok], t.cutoff, f.effect.left, f.effect.right)
        g = None if edge is None else again(replace(t, cutoff=edge[1], gap=edge))
        if g is not None and g.effect.estimate * f.effect.estimate > 0:
            f, t = g, g.test
            s = steps_of(table, f, t)
    there = at_the_levels(s, t.cutoff, s.lines, s.width)
    if t.label is None:  # else somebody, or a rule, has fixed the place
        way = climb(s, t.cutoff, there) if timed else None
        g = None if way is None else _as_climb(table, f, s, *way, again)
        if g is not None:
            return g
        place = None if there is not False else another_date(s, t.cutoff, *t.cutoff_ci)
        if place is not None:
            b = int(np.searchsorted(s.start, place - 1e-9))
            g = again(replace(t, cutoff=place, gap=(float(s.end[b - 1]), place)))
            f, there = (g, True) if _holds(table, g, f) else (f, there)
    if there is False and (width := shorter(s, t.cutoff)) is not None:
        g = again(f.test, width)
        f, there = (g, True) if _holds(table, g, f) else (f, there)
    f.add(Check(NEAREST[0 if timed else 1], there, {
        True: "the nearest values on both sides lie at the two levels",
        False: "the nearest values do not lie at the two levels: this is no jump at that "
               f"{'date' if timed else 'point'}",
        None: "the values scatter too much for the nearest few to say where the levels are"}[there],
        decisive=t.label is None))
    return f


def _holds(table: ColumnTable, g: Finding, f: Finding) -> bool:
    """Does the finding, measured in another way, still say the same, and at the right place?"""
    if not g.effect.estimate * f.effect.estimate > 0:
        return False
    s = steps_of(table, g, g.test)
    return s is not None and at_the_levels(s, g.test.cutoff, s.lines, s.width) is not False


def _as_climb(table: ColumnTable, f: Finding, s: Steps, a: int, b: int,
              again: Callable[..., Finding]) -> Finding | None:
    """A change that takes several steps: the level after the last one against what the time before
    the first one implies. The values on the way are left out of both lines."""
    t, r = f.test, table[f.test.running]
    way = float(s.start[a + 1]), float(s.start[b])
    g = again(replace(t, cutoff=way[1], cutoff_ci=(float(s.end[a]), way[1]),
                      gap=(float(s.end[a]), way[1]), outside=(*t.outside, way)))
    v, e = g.evidence.get("values"), g.effect
    told = _told(v, e)
    if not (np.isfinite(e.ci).all() and e.estimate * f.effect.estimate > 0 and told.size):
        return None
    months = "edges" in g.evidence and way[1] - way[0] > 25 * (b - a - 1) / 365
    x, y = (r.show(float(s.start[i])) if months else r.place(float(q))
            for i, q in ((a, s.end[a]), (b, s.start[b])))

    def levels(y: np.ndarray) -> tuple[str, str]:
        """What is read in the table at both ends of the way."""
        from_, to = y[[a, b]]
        return (f"{count_of(from_):,.0f}", f"{count_of(to):,.0f}") if v is None else (
            _level(v, from_), _level(v, to)) if _ends(v) is not None else apart(
            _plain(v, from_), _plain(v, to))

    own, where = f.evidence["series"].treated if "series" in f.evidence else s.y, _where(r, g.test)
    (was, now), way_of = levels(own), "rises" if e.estimate > 0 else "falls"
    moves = f"{way_of} from {was} {_on(x)} to {now} {_on(y)}, step by step and not at one date"
    if v is None:
        step = step_name(float(g.evidence["edges"][1] - g.evidence["edges"][0]), r)
        what = f"{re.split(' (?:jumps|drops) ', g.headline)[0]} per {step}"
        then, behind = f"At the end there are {told.size}", "the time before implies"
    else:
        what = capitalized(_average(v, table.rows_are))
        then, behind = f"At the end it is {told.size}", "the time before implies"
    if "series" in f.evidence:
        what += f" for {called(table[t.group])}"
        behind, rest = f"all other {table.rows_are} imply", f.evidence["series"].control
        if (own[b] - own[a]) / e.estimate < 0.5:  # most of it is what the others did
            them, then_them = levels(rest)
            moves = (f"is {was} {_on(x)} and {now} {_on(y)}, while that of all other "
                     f"{table.rows_are} goes from {them} to {then_them}, step by step and not at "
                     "one date")
    interval = "" if told.rough else f" (95% interval {told.interval})"
    g.sentence = (
        f"{what} {moves}. {then} {than(told.size)} {behind}{interval}."
        f"{g.sentence.partition(f'{told.both}.')[2]}")
    for old, new in (("A jump in", "A gradual rise in"), ("A drop in", "A gradual fall in"),
                     (f" jumps {where}", f" rises gradually {where}"),
                     (f" drops {where}", f" falls gradually {where}"),
                     (where, f"between {x} and {y}")):
        g.headline = g.headline.replace(old, new, 1)
    g.assumption = g.assumption.replace("at that moment", "during that time")
    g.evidence["climb"] = way
    g.test = replace(g.test, outside=t.outside)  # nothing ended again on the way
    g.checks = [c for c in g.checks if c.name != "sharp"]  # a climb is not
    g.add(Check(NEAREST[0], None, f"the change takes from {x} to {y}, step by step: it "
                "is no jump at one date", needed=True), first=True)
    return g


def _on(when: str) -> str:
    return f"{'on' if re.fullmatch('[0-9]+-[0-9]+-[0-9]+', when) else 'in'} {when}"
