"""What the page says about a change that lasts only for a while (:mod:`natex.sweep.spells`).

Its size is the level during the spell against a straight line through the time before and
after it. The checks are those of a jump, asked about a stretch of time and not about a date,
and two of its own:

``back afterwards``  is the level afterwards where it would have been anyway?
``not every year``   does the same happen at this time of other years? That is a season, and in
                     a table of two years nothing else tells it from an event
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from natex.data.parse import name_words
from natex.sweep.breaks import bin_series, row_scanner
from natex.sweep.columns import ColumnTable, Variable
from natex.sweep.designs import ROWS, Test, count_edges, counts, periods_out, without_season
from natex.sweep.did import (
    GroupSeries,
    _gap_scanner,
    gap_effect,
    group_series,
    in_space_placebo,
)
from natex.sweep.findings import (
    CAUSAL,
    Check,
    Effect,
    Finding,
    _against,
    _answer,
    _average,
    _change,
    _held_out,
    _left_out,
    _one_group,
    _others,
    _over,
    _placebo,
    _sharp,
    _size,
    _the,
    _title,
    _told,
    _verdict,
    _window,
    grade_of,
    season_words,
    step_name,
    who,
)
from natex.sweep.local import ITSELF, HeldOut, drop_groups
from natex.sweep.spells import (
    SPELL,
    Course,
    Noise,
    SpellScanner,
    SpellSize,
    counted,
    during,
    found_again,
    of_gap,
    of_rows,
    parts,
    placebo_spells,
    seams,
    spell_size,
)
from natex.words import capitalized

WHAT = "temporary change"
CYCLES = {"month": 12.0, "quarter": 4.0, "week": 52.0, "day": 7.0, "hour": 24.0}
AROUND = "the time before and after"


def tell(table: ColumnTable, t: Test, r: Variable, rng: np.random.Generator) -> Finding:
    """Measure, check and describe a spell: of all rows, of one group, or of the number of rows."""
    return {"did": _of_a_group, "arrivals": _of_counts}.get(t.design, _of_all)(table, t, r, rng)


def when(r: Variable, t: Test) -> str:
    """The time of a spell in words. Counting steps and named stretches last to their end."""
    return during(r, t.cutoff, t.end, whole=t.counts == "periods" or bool(np.isfinite(t.named)))


# ---------------------------------------------------------------------------------------
# what all three have in common
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Seen:
    """A spell in its series, measured in several ways."""

    course: Course
    size: SpellSize
    checks: list[Check]
    evidence: dict


def _seen(c: Course, r: Variable, t: Test, x: np.ndarray | None = None) -> _Seen:
    """``x``: the times of the rows behind the course, where a period without any has no value."""
    s = spell_size(c, rho=0.0 if np.isnan(t.rho) else t.rho)
    if not np.isfinite(s.estimate):
        raise ValueError("too few periods next to the spell")
    widths = {m: spell_size(c, width=m * s.width).estimate for m in (0.5, 0.7, 1.4, 2.0)}
    ratio = np.array([_over(e, s.estimate) for e in widths.values()])
    ratio = ratio[np.isfinite(ratio)]
    fake = placebo_spells(c, s.width)
    k = fake.effects.size
    checks = [
        replace(_placebo(fake.p_value, k, "stretches of the same length"), name="placebo dates"),
        _window({1.0: s.estimate, **widths},
                bool(ratio.size and np.all((ratio > 0.4) & (ratio < 2.5)))),
        _back(s), *_not_every_year(c, r, t, s, x),
    ]
    return _Seen(c, s, checks, {
        "placebo": fake.effects, "placebo_own": fake.own, "widths": widths | {1.0: s.estimate},
        "course": c, "size": s})


def _back(s: SpellSize) -> Check:
    """Is it over?"""
    share = f"{abs(s.remains):.0%} of the change"
    return _verdict(
        "back afterwards", s.remains, abs(s.remains) < 0.5,
        "afterwards the level is where it would have been anyway"
        if abs(s.remains) < 0.1 else
        f"afterwards most of the change is gone ({abs(s.remains):.0%} of it remains)"
        if s.remains > 0 else
        f"afterwards the level is a little off in the other direction, by {share}",
        "afterwards the level has not come back at all: it may last" if s.remains >= 1 else
        f"afterwards {share} is still there: it may last" if s.remains > 0 else
        f"afterwards the level is off by {share} in the other direction",
        "too few periods before or after it to see whether the level returns")


def _turn(r: Variable) -> float | None:
    """How long a cycle of this time axis is, if it can show one."""
    if r.transform == "date":
        return 1.0
    words = {w.removesuffix("s") for w in name_words(r.key)}
    return next((n for k, n in CYCLES.items() if k in words), None)


def _not_every_year(c: Course, r: Variable, t: Test, s: SpellSize, x: np.ndarray | None
                    ) -> list[Check]:
    """Ice cream sells in summer. Where the table holds the same time of other years, the level
    must not change like this in them."""
    turn = _turn(r)
    if turn is None or t.end - t.cutoff > 0.75 * turn or np.median(np.diff(c.at)) > 0.3 * turn:
        return []
    name = "not every year" if r.transform == "date" else "not in every cycle"
    beside, seen = c.part(~c.inside), []
    slack = 0.004 * turn  # the first of September is not always the same share of a year

    def spanned(a: float, b: float) -> float:
        """How much of a stretch of time the rows cover."""
        rows = x[(x >= a) & (x < b)]
        return float(np.ptp(rows)) if rows.size else -1.0

    own = 0.0 if x is None else spanned(t.cutoff, t.end) / 2
    k = np.arange(1, 1 + int(np.ptp(c.at) / turn)) if np.isfinite(s.width) else ()
    for shift in turn * np.r_[-np.asarray(k), k] if len(k) else ():
        a, b = t.cutoff + shift - slack, t.end + shift - slack
        there = (beside.at >= a) & (beside.at < b)
        known = there.any() and (x is None or spanned(a, b) >= own)
        if known and beside.at[0] <= t.cutoff + shift and t.end + shift <= beside.at[-1]:
            e = spell_size(replace(beside, inside=there), width=s.width).estimate
            if np.isfinite(e):
                seen.append(e)
    alike = _over(float(np.mean(seen)), s.estimate) if seen else float("nan")
    n, years = len(seen), "years" if r.transform == "date" else "cycles"
    others = f"{n} other {years.removesuffix('s') if n == 1 else years}"
    return [replace(_verdict(
        name, alike, alike < 0.5,
        f"at the same time of {others} nothing like it happens",
        f"at the same time of {others} the level changes alike ({alike:.0%} of this on average): "
        "it is a season and no event",
        f"no other {years.removesuffix('s')} in the table to compare this time with"),
        decisive=True)]


def _again(
    x: np.ndarray, inside: np.ndarray, unit: np.ndarray | None, independent: bool, rng, look,
    measure,
) -> HeldOut:
    """Found in one half of the data, and there in the other half?"""
    whole = parts(x, inside, rng, unit=unit, independent=independent)
    return found_again(whole, look, measure)


# ---------------------------------------------------------------------------------------
# an average along time
# ---------------------------------------------------------------------------------------


def _of_all(table: ColumnTable, t: Test, r: Variable, rng: np.random.Generator) -> Finding:
    v = table.along(r.key, t.target, break_at=(t.cutoff, SPELL, t.end))
    ok = np.isfinite(r.values) & np.isfinite(v.values)
    x, y, (first, end) = r.values[ok], v.values[ok], (t.cutoff, t.end)
    ids = table.dependent(r.key, v.key)
    alone = ids is None
    b = bin_series(x, split=(first, end, *seams(t)))

    def noise(bins, rows) -> Noise | None:
        return of_rows(x[rows], bins.index, y[rows], bins.count) if alone else None

    seen = _seen(Course.of(b, y, first, end, noise(b, slice(None))), r, t, x)
    s, inside = seen.size, (x >= first) & (x < end)

    def look(rows: np.ndarray):
        scan, part = row_scanner(x[rows], serial=table.serial(r.key), kinds=())
        known = noise(part, rows)
        found = SpellScanner(scan).locate(part.mean(y[rows]),
                                          None if known is None else known.alone)
        return None if found is None else (part.start[found[0]], part.start[found[1]], found[2])

    def measure(rows: np.ndarray, a: float, z: float) -> SpellSize:
        part = bin_series(x[rows], split=(a, z))
        return spell_size(Course.of(part, y[rows], a, z, noise(part, rows)))

    panel = table.panel is not None
    held = _again(x, inside, ids[ok] if panel else None, alone, rng, look, measure)
    near = (x >= first - s.width) & (x <= end + s.width)
    others = {k: a[ok] for k, a in table.categories.items() if k not in (r.source, v.source)}

    def without(keep: np.ndarray) -> float:
        part = bin_series(x[keep], split=(first, end))
        return spell_size(Course.of(part, y[keep], first, end), width=s.width).estimate

    raw = _held_fixed(x[near], y[near], first, end)
    kept = {k: _over(_held_fixed(x[near], y[near], first, end, a[near]), raw)
            for k, a in others.items() if np.unique([str(q) for q in a[near]]).size > 1}
    checks = [
        *seen.checks, _held_out(held.confirmed, held.n_halves, held.effect),
        _one_group(drop_groups(without, near, others)),
        _others("mix of rows", kept, "categories")[0], _size(s.ci),
    ]
    e = Effect(s.estimate, s.se, s.ci, s.level - s.estimate, s.level, bandwidth=s.width)
    rows, time, told = table.rows_are, when(r, t), _told(v, e)
    the, average = _the(v, rows), _average(v, rows)
    return Finding(
        t, e, checks, grade_of(checks, comparison=False),
        _title(t, f"A temporary {_rise(e, told)} in {the} {time}",
               f"{WHAT} in {the} {time}"),
        _answer(t, e, told, f"{capitalized(time)} {average} is {told.right} instead of "
                f"{told.the_left} that {AROUND} implies{told.both}.",
                f"{capitalized(time)} {average} is {told.right}, and {AROUND} implies {told.left}",
                WHAT) + season_words(v.season),
        f"{CAUSAL} nothing else was different at that time; there is no comparison group.",
        comparison=False,
        evidence=seen.evidence | {"held_out": held.cutoffs, "held_out_effect": held.effect,
                                  "values": v, "season": v.season})


def _rise(e: Effect, told) -> str:
    if told is not None and not told.size:  # both levels are beyond the same end of the scale
        return "change"
    return "rise" if e.estimate > 0 else "drop"


def _held_fixed(x: np.ndarray, y: np.ndarray, first: float, end: float,
                category: np.ndarray | None = None) -> float:
    """The size among rows of the same category, as far as there are any.

    Rows of a kind that only that time has show no change: other rows are in the table then. They
    count as rows without one."""
    inside, seen, at = (x >= first) & (x < end), 1.0, np.zeros(x.size, dtype=int)
    if category is not None:
        at = np.unique([str(v) for v in category], return_inverse=True)[1]
        others = np.bincount(at, ~inside)
        usual = float((others[at[~inside]] > 1).mean())
        if usual < 0.5:
            return float("nan")  # most rows are of a kind of their own
        seen = min(1.0, float((others[at[inside]] > 0).mean()) / usual)
    size = np.bincount(at)
    t, d, z = (v - (np.bincount(at, v) / size)[at] for v in (x - first, inside.astype(float), y))
    if x.size < 30 or not t @ t > 0:
        return float("nan")
    d, z = d - t * (t @ d) / (t @ t), z - t * (t @ z) / (t @ t)
    alone = d @ d > 1e-9 * inside.sum()
    return seen * float(d @ z / (d @ d)) if alone else 0.0 if category is not None else float("nan")


# ---------------------------------------------------------------------------------------
# one group against the others
# ---------------------------------------------------------------------------------------


def _of_a_group(table: ColumnTable, t: Test, r: Variable, rng: np.random.Generator) -> Finding:
    v = table.along(r.key, t.target, t.group, break_at=(t.cutoff, SPELL, t.end))
    g, panel, (first, end) = table[t.group], table.periods(r.key), (t.cutoff, t.end)
    everyone = np.isfinite(r.values) & np.isfinite(v.values) & np.isfinite(g.values)
    x, y, flag = r.values[everyone], v.values[everyone], g.values[everyone]
    ids = table.dependent(r.key, v.key)
    alone = ids is None
    s = group_series(x, y, flag, split=(first, end), panel=panel)
    if s is None:
        raise ValueError("too few rows of the group or of the others next to the spell")

    def course(q: GroupSeries, a: float = first, z: float = end) -> Course:
        return Course(q.center, q.difference, q.weights, (q.start >= a) & (q.start < z),
                      q.noise[0] if alone and q.noise is not None else None)

    seen = _seen(course(s), r, t, x[flag == 1])
    n, inside = seen.size, (x >= first) & (x < end)
    gap = gap_effect(s, first, SPELL, rho=t.rho, end=end)
    drifting = gap.pretrend_p <= 0.05

    def look(rows: np.ndarray):
        q = group_series(x[rows], y[rows], flag[rows], panel=panel)
        if q is None:
            return None
        known = of_gap(q, x[rows], y[rows], flag[rows]) if alone else None
        found = SpellScanner(_gap_scanner(q, (), None)).locate(
            q.difference, None if known is None else known.alone)
        return None if found is None else (q.start[found[0]], q.start[found[1]], found[2])

    def measure(rows: np.ndarray, a: float, z: float) -> SpellSize | None:
        q = group_series(x[rows], y[rows], flag[rows], split=(a, z), panel=panel)
        return None if q is None else spell_size(course(q, a, z))

    held = _again(x, inside, ids[everyone] if panel else None, alone, rng, look, measure)
    own = _against(table, g)
    rivals, p_space = np.zeros(0), float("nan")
    if own is not None:
        space = in_space_placebo(r.values, v.values, own, ITSELF, first, SPELL, panel=panel,
                                 end=end)
        rivals, p_space = np.array(list(space.effects.values())), space.p_value

    def without(keep: np.ndarray) -> float:
        q = group_series(x[keep], y[keep], flag[keep], split=(first, end), panel=panel)
        return float("nan") if q is None else spell_size(course(q), width=n.width).estimate

    others = {k: a[everyone] for k, a in table.categories.items()
              if k not in (r.source, v.source, g.source)}
    if own is not None:
        others[g.source] = own[everyone]
    drop = drop_groups(without, np.ones(x.size, dtype=bool), others)
    both = gap_effect(replace(s, treated=s.control, control=0 * s.control), first, SPELL,
                      rho=t.rho, end=end)
    together = both.p_value <= 0.01 and abs(both.estimate) >= abs(n.estimate)
    common = _change(v, Effect(both.estimate, both.se, both.ci, 0.0, both.estimate))[0]
    rows, time = table.rows_are, when(r, t)
    checks = [
        _verdict("parallel before", gap.course_p, gap.course_p > 0.05,
                 "the gap to the others was drifting before and after, but steadily, and that "
                 f"drift is taken out (p = {gap.course_p:.2g} for a change of course)",
                 "the gap to the others changed course at other times as well (p = "
                 f"{gap.course_p:.2g})",
                 "too few other periods to check the trend") if drifting else
        _verdict("parallel before", gap.pretrend_p, gap.pretrend_p > 0.05,
                 "the gap to the others was not drifting before and after (p = "
                 f"{gap.pretrend_p:.2g})", "", "too few other periods to check the trend"),
        replace(_placebo(p_space, rivals.size, "groups"), decisive=True),
        _verdict("others stay calm", both.p_value, not together,
                 f"all other {rows} change less at that time, or not at all",
                 f"all other {rows} change at the same time ({common}): something happened to "
                 "everybody", f"too few periods to see what all other {rows} do"),
        _sharp(t, True), *seen.checks,
        _held_out(held.confirmed, held.n_halves, held.effect), _one_group(drop), _size(n.ci),
    ]
    during_it = course(s).inside
    level = float(np.average(s.treated[during_it], weights=s.n_treated[during_it]))
    e = Effect(n.estimate, n.se, n.ci, level - n.estimate, level, bandwidth=n.width)
    told, whom = _told(v, e), who(g)
    the, average = _the(v, rows), f"{_average(v, rows)} for {g.key}"
    headline = _title(t, f"A temporary {_rise(e, told)} in {the} for {whom} {time}, but not for "
                      "the others", f"{WHAT} in {the} for {whom} {time}, compared with the others")
    if together and t.clear:
        more = "more" if both.estimate * n.estimate > 0 else "less"
        headline = (f"A temporary {'rise' if both.estimate > 0 else 'drop'} in {the} {time}, and "
                    f"for {whom} {more} than for the others")
    sentence = _answer(
        t, e, told, f"{capitalized(time)} {average} is {told.right} instead of {told.the_left} "
        f"that all other {rows} imply{told.both}.",
        f"{capitalized(time)} {average} is {told.right}, and all other {rows} imply {told.left}",
        WHAT)
    mine, rest = f"{rows} with {g.key}", f"other {rows}"
    for one, used, these, those in ((1, s.n_treated, mine, rest), (0, s.n_control, rest, mine)):
        here = int((flag == one).sum())
        sentence += _left_out(here - int(used.sum()), here, these, f"there are no {those} from the "
                              "same period")
    path = (f"drifting away from the other {rows} at the same pace" if drifting else
            f"moving in parallel with the other {rows}")
    return Finding(
        t, e, checks, grade_of(checks, comparison=not drifting), headline,
        sentence + season_words(v.season), f"{CAUSAL} {whom} would otherwise have kept {path}.",
        comparison=not drifting,
        evidence=seen.evidence | {
            "placebo_groups": rivals, "series": s, "gap_line": n.line, "held_out": held.cutoffs,
            "held_out_effect": held.effect, "parallel": gap.parallel, "values": v,
            "season": v.season})


# ---------------------------------------------------------------------------------------
# the number of rows
# ---------------------------------------------------------------------------------------


def _of_counts(table: ColumnTable, t: Test, r: Variable, rng: np.random.Generator) -> Finding:
    known = np.isfinite(r.values)
    x, group = r.values[known], None if t.target == ROWS else t.target.removeprefix(f"{ROWS}: ")
    mine = None if group is None else table[group].values[known] == 1
    edges = count_edges(x, True, t.cutoff, t.end)
    inside = (edges[:-1] >= t.cutoff - 1e-9) & (edges[:-1] < t.end - 1e-9)
    there = ~periods_out(edges, t.without)

    def course(keep: np.ndarray | None) -> tuple[Course, np.ndarray, str | None]:
        z, season = without_season(r, edges, np.where(there, counts(x, edges, keep), np.nan),
                                   shape=inside.astype(float))
        return Course(edges[:-1] + np.diff(edges) / 2, z, np.ones(z.size), inside,
                      counted(z.size).variance).part(there), z, season

    c, every, season = course(mine)
    seen = _seen(c, r, t)
    s = seen.size
    e, scaled = _as_counted(s, counts(x, edges, mine)[inside],
                            np.histogram(x if mine is None else x[mine], edges)[0][inside])
    rows, time, told = table.rows_are, when(r, t), _told(None, e)
    of, checks, calm = rows if group is None else f"{rows} with {group}", list(seen.checks), None
    if group is not None:
        rest = spell_size(course(~mine)[0], rho=0.0 if np.isnan(t.rho) else t.rho)
        other = Effect(rest.estimate, rest.se, rest.ci, rest.level - rest.estimate, rest.level)
        size = _told(None, other).size
        calm = not (rest.p_value <= 0.01 and _over(_growth(other), _growth(e)) > 0.5)
        checks.insert(1, _verdict(
            "others stay calm", rest.p_value, calm,
            f"the number of all other {rows} changes less at that time, or not at all",
            f"the number of all other {rows} changes at the same time, too ({size})",
            f"too few periods to see what all other {rows} do"))
    checks.append(_size(s.ci))
    step = step_name(float(edges[1] - edges[0]), r)
    unit = "" if inside.sum() == 1 else f" per {step}"
    seen_then = f"{capitalized(time)} there are {told.right} {of}{unit}"
    sentence = _answer(
        t, e, told, f"{seen_then} instead of {told.the_left} that {AROUND} implies{told.both}.",
        f"{seen_then}, and {AROUND} implies {told.left}", WHAT) + season_words(season)
    total = x.size if mine is None else int(mine.sum())
    sentence += _left_out(total - t.rows if t.rows else 0, total, of,
                          f"the last {step} may not be complete")
    return Finding(
        t, e, checks, grade_of(checks, comparison=False),
        _title(t, f"A temporary {_rise(e, told)} in the number of {of} {time}",
               f"{WHAT} in the number of {of} {time}"), sentence,
        f"{CAUSAL} nothing else was different for {who(table[group])} at that time." if calm else
        f"{CAUSAL} nothing else was different at that time; there is no comparison group.",
        comparison=False,
        evidence=seen.evidence | {
            "edges": edges, "counts": every, "season": season,
            "placebo": scaled * seen.evidence["placebo"],
            "placebo_own": scaled * seen.evidence["placebo_own"],
            "widths": {m: scaled * w for m, w in seen.evidence["widths"].items()}})


def _as_counted(s: SpellSize, z: np.ndarray, rows: np.ndarray) -> tuple[Effect, float]:
    """The size next to the number of rows that anybody finds in the table: with the season, and
    with 28 days in February. ``z`` are the counts of the spell before the season was taken out.
    Also the factor that all other differences need to be told in the same way."""
    level = 2 * np.sqrt(rows.mean() + 3 / 8)
    f = level / z.mean()
    return Effect(f * s.estimate, f * s.se, (f * s.ci[0], f * s.ci[1]), level - f * s.estimate,
                  level, bandwidth=s.width), f


def _growth(e: Effect) -> float:
    """How far a number of rows is from the one that was implied, on a logarithmic scale."""
    left, right = (max(q, 0.0) ** 2 / 4 for q in (e.left, e.right))
    return float(np.log((right + 0.05) / (left + 0.05)))
